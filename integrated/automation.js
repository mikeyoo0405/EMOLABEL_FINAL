// Appended at response time. All manual editing, prelabeling and saving use app.js.
{
  const toggle = document.createElement('button');
  toggle.textContent = '자동 수집';
  toggle.type = 'button';
  document.querySelector('.loader-controls').append(toggle);
  const panel = document.createElement('section');
  panel.hidden = true;
  panel.style.cssText = 'padding:10px 18px;background:var(--surface);border-bottom:1px solid var(--line)';
  panel.innerHTML = `
    <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
      <select aria-label="수집 방식"><option value="urls">영상 URL</option><option value="channel">채널</option></select>
      <textarea rows="2" aria-label="수집할 주소" style="flex:1;min-width:220px;padding:7px"></textarea>
      <label hidden>목표 검수 클립 수 <input type="number" value="10" min="1" max="100" style="width:64px"></label>
      <button class="primary" type="button">영상 가져오기</button>
      <span class="status" role="status"></span>
    </div>
    <div style="display:flex;gap:5px;flex-wrap:wrap;max-height:135px;overflow:auto;margin-top:6px"></div>`;
  document.querySelector('#loader-bar').after(panel);
  const summary = document.createElement('div');
  summary.style.cssText = 'padding:7px 18px;background:var(--accent-soft);font-size:13px;color:var(--accent-dark);display:flex;flex-wrap:wrap;gap:6px 20px';
  summary.setAttribute('aria-live','polite');
  document.querySelector('#loader-bar').after(summary);
  const values = {};
  for (const [k, name] of Object.entries({gender:'성별 · audEERING', text:'텍스트 · HowRU',
      audio:'음성 · emotion2vec+', combined:'통합 감정'})) {
    const cell = document.createElement('span');
    cell.textContent = name + '  ';
    values[k] = document.createElement('strong');
    cell.append(values[k]);
    summary.append(cell);
  }
  const setup = {text:'확인 중', audio:'확인 중'};
  let displayed = null, currentButton = null;
  function describe(p) {
    if (p?.reason === 'unsupported_emotion') {
      return p.native ? '원분류 1위 ' + p.native : '보류 (4종 외 합산 최고)';
    }
    if (p?.reason === 'tied_scores') return '보류 (동점)';
    if (p?.reason === 'missing_valid_scores') return '보류 (분석값 부족)';
    const names = {missing:'설정 필요', failed:'분석 실패', pending:'미분석', abstained:'판단 보류'};
    return state.emotionLabel?.[p?.label] || p?.label || names[p?.status] || '미확정';
  }
  function clearAnalysis() {
    displayed = null;
    currentButton = null;
    values.gender.textContent = '대기';
    values.text.textContent = setup.text;
    values.audio.textContent = setup.audio;
    values.combined.textContent = '클립 선택 대기';
  }
  function showAnalysis(models, gender) {
    displayed = state.clipId;
    values.gender.textContent = state.genderLabel[gender] || '미확정';
    values.text.textContent = describe(models?.text);
    values.audio.textContent = describe(models?.audio);
    const left = models?.text?.label, right = models?.audio?.label;
    values.combined.textContent = describe(models?.combined) +
      (left && right ? (left === right ? ' · 일치' : ' · 불일치, 검수 필요') : '');
  }
  clearAnalysis();
  api('/team/models').then(m => {
    for (const k of ['text','audio']) setup[k] =
      ({configured:'설정됨',missing:'설정 필요',invalid:'파일 확인 필요'})[m[k]] || '확인 필요';
  }).catch(() => { setup.text = setup.audio = '설정 확인 실패'; })
    .finally(() => { if (!state.clipId && !displayed) clearAnalysis(); });

  // Extend the manual flow without changing the lab's files or save handler.
  const labReset = resetLabelPanel, labPrelabel = prelabel;
  resetLabelPanel = function() {
    const saved = displayed && displayed === state.clipId &&
      el.saveStatus.textContent === state.clipId + ' 저장 완료';
    const label = saved && getRadio('emotion');
    labReset();
    if (!saved) { clearAnalysis(); return; }
    const confirmation = ' · 저장 완료 ' + (state.emotionLabel[label] || label);
    values.combined.textContent += confirmation;
    if (currentButton) currentButton.textContent = '✓ ' + currentButton.textContent + confirmation;
  };
  prelabel = async function(key) {
    clearAnalysis();
    values.gender.textContent = '분석 중';
    try {
      await labPrelabel(key);
      if (state.clipId !== key) return;
      const gender = getRadio('gender');
      values.gender.textContent = state.genderLabel[gender] || '미확정';
      values.combined.textContent = '분석 중';
      const models = await api('/team/manual/' + encodeURIComponent(key), {method:'POST',body:'{}'});
      if (state.clipId !== key) return;
      showAnalysis(models, gender);
      if (!getRadio('emotion') && models.combined?.label) {
        setRadio('emotion', models.combined.label);
        updateSaveEnabled();
      }
    } catch (e) {
      if (state.clipId === key) {
        values.combined.textContent = '분석 실패 · 직접 검수';
        if (values.gender.textContent === '분석 중') values.gender.textContent = '확인 필요';
      }
      throw e;
    }
  };
  const kind = panel.querySelector('select'), input = panel.querySelector('textarea');
  const count = panel.querySelector('input'), run = panel.querySelector('button');
  const progress = panel.querySelector('span'), list = panel.lastElementChild;
  let batch = localStorage.getItem('emolabel_integrated_job'), loading = false, pollTimer;
  const showKind = () => {
    count.parentElement.hidden = kind.value !== 'channel';
    count.title = '전달용과 검수 필요를 포함합니다. 원본은 목표의 10배까지, 최대 500개를 받습니다.';
    input.placeholder = kind.value === 'channel' ? '채널 URL 또는 @handle' : 'YouTube URL을 한 줄에 하나씩 입력하세요';
  };
  kind.onchange = showKind;
  showKind();
  toggle.onclick = () => {
    panel.hidden = !panel.hidden;
    if (!panel.hidden && batch && !run.disabled && !loading) refresh(batch);
  };

  async function openCandidate(id, n, clip, button) {
    if (loading || state.busy || !state.config || id !== batch) return;
    if (state.clipId && !confirm('저장하지 않은 현재 입력을 닫고 다른 구간을 여시겠습니까?')) return;
    loading = true;
    run.disabled = true;
    const previous = state.ws;
    const oldInput = el.urlInput.value;
    el.urlInput.value = 'emolabel-local:' + id + ':' + n;
    el.urlInput.disabled = true;
    try {
      await loadVideo();
      if (!state.ws || state.ws === previous || state.video?.video_id !== clip.video_id) return;
      el.urlInput.value = state.video.url;
      const ws = state.ws;
      if (!ws.getDuration()) {
        await new Promise((resolve, reject) => {
          const timer = setTimeout(() => reject(new Error('파형 로딩 시간 초과')), 15000);
          ws.once('ready', () => { clearTimeout(timer); resolve(); });
        });
      }
      if (state.ws !== ws || state.busy || state.clipId) return;
      const start = clip.start_ms / 1000, end = clip.end_ms / 1000;
      setRegionBounds(start, end);
      ws.setTime(start);
      if (!state.region || Math.abs(state.region.start - start) > .001 ||
          Math.abs(state.region.end - end) > .001) throw new Error('구간 시각을 확인하세요.');
      const existing = state.video.clips.find(c => c.start_s === start && c.end_s === end);
      if (clip.team_status && !existing?.annotated && !clip.saved) {
        state.busy = true;
        el.extractBtn.disabled = true;
        try {
          setStatus(el.extractStatus, '검수 준비 중…', 'busy');
          const result = await api('/automation/' + encodeURIComponent(id) + '/review/' + n,
            {method:'POST', body:'{}'});
          if (id !== batch || ws !== state.ws || state.clipId) return;
          if (!state.region || Math.abs(state.region.start-start) > .001 || Math.abs(state.region.end-end) > .001) {
            throw new Error('구간이 바뀌었습니다. 후보를 다시 선택하세요.');
          }
          state.pendingOverwrite = false;
          el.extractBtn.textContent = EXTRACT_TEXT;
          state.clipId = result.clip_id;
          openLabelPanel(result.clip_id);
          showAnalysis(result.models, result.gender);
          currentButton = button;
          el.transcript.value = result.transcript || '';
          el.asrInfo.textContent = result.transcript ? 'faster-whisper' : '대사 확인 필요';
          setRadio('gender', result.transcript ? result.gender : 'unknown');
          setRadio('emotion', result.emotion || null);
          el.genderInfo.textContent = 'AI 예측 · ' + (state.genderLabel[result.gender] || '미확정') +
            ' · ' + (state.emotionLabel[result.emotion] || describe(result.models?.combined)) +
            (result.disagreement ? ' · 음성·텍스트 불일치' : '');
          renderQC(result.qc);
          updateSaveEnabled();
          setStatus(el.extractStatus, result.needs_config ? '감정 모델 설정 필요 · 직접 입력 가능합니다.' :
            clip.team_status === 'error' ? '분석 실패 · 직접 입력하세요.' :
            'AI 예측을 검토한 뒤 저장하세요.', clip.team_status === 'error' ? 'error' : 'ok');
        } finally {
          state.busy = false;
          el.extractBtn.disabled = !state.region;
        }
        return;
      }
      if (existing || clip.saved) {
        if (clip.models) {
          showAnalysis(clip.models, clip.gender);
          if (clip.confirmed) values.combined.textContent += ' · 저장 완료 ' + (state.emotionLabel[clip.confirmed] || clip.confirmed);
        }
        setStatus(el.status, existing?.annotated || clip.saved ? '이미 저장된 구간입니다.' : '이미 추출된 구간입니다.');
        return;
      }
      setStatus(el.status, '자동 선정 구간을 불러왔습니다.', 'ok');
      await extractClip();
    } catch (e) {
      setStatus(el.status, e.message, 'error');
    } finally {
      if (el.urlInput.value.startsWith('emolabel-local:')) el.urlInput.value = oldInput;
      el.urlInput.disabled = false;
      loading = false;
      run.disabled = false;
    }
  }

  async function refresh(id) {
    clearTimeout(pollTimer);
    try {
      const job = await api('/automation/' + encodeURIComponent(id));
      if (batch !== id) return;
      if (job.status === 'failed') {
        const messages = {key:'채널 탐색용 YouTube 키를 확인하세요.', input:'입력한 주소를 확인하세요.',
          interrupted:'수집이 중단됐습니다.'};
        throw new Error(messages[job.reason] || '자동 수집 실패 · ' + job.reason);
      }
      if (job.status !== 'complete') {
        run.disabled = true;
        const phase = job.status === 'analysis' ? '발화 구간 추출 중…' : '영상 수집 중…';
        setStatus(progress, job.status === 'classifying' ? '성별·감정 분석 ' + job.n + ' / ' + job.total + '개' :
          (job.total ? '검수 클립 ' + job.n + ' / ' + job.total + '개 · ' + phase : phase), 'busy');
        pollTimer = setTimeout(() => refresh(id), 2000);
        return;
      }
      list.replaceChildren();
      const target = job.target || 0;
      const extras = [];
      job.clips.forEach((clip, n) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.textContent = (clip.saved ? '✓ ' : '') + (clip.title || clip.video_id) + ' · ' +
          fmt(clip.start_ms/1000) + '–' + fmt(clip.end_ms/1000) + '초';
        if (clip.flags?.length) b.textContent += ' · 검수 필요 (' + clip.flags.join(', ') + ')';
        if (clip.team_status === 'error') b.textContent += ' · 분석 실패';
        if (clip.team_status === 'review') b.textContent += ' · AI 확인 필요';
        if (clip.models) {
          b.style.whiteSpace = 'pre-line';
          b.style.textAlign = 'left';
          b.textContent += '\n' + (state.genderLabel?.[clip.gender] || '성별 미확정') +
            ' · 텍스트 ' + describe(clip.models.text) + ' · 음성 ' + describe(clip.models.audio) +
            ' · 통합 ' + describe(clip.models.combined);
          if (clip.confirmed) b.textContent += ' · 저장 완료 ' + (state.emotionLabel?.[clip.confirmed] || clip.confirmed);
        }
        b.onclick = () => openCandidate(id, n, clip, b);
        if (target && n >= target) extras.push(b);
        else list.append(b);
      });
      if (extras.length) {
        const more = document.createElement('button');
        more.type = 'button';
        more.textContent = '추가 클립 ' + extras.length + '개 보기';
        more.onclick = () => { more.remove(); extras.forEach(b => list.append(b)); };
        list.append(more);
      }
      const missing = target - job.clips.length;
      const goal = target ? '검수 클립 ' + job.clips.length + ' / ' + target + '개' +
        (missing > 0 ? ' · ' + missing + '개 부족 (' + (job.shortfall_reason === 'limit' ? '탐색 한도' : '이번 검색 종료') + ')' : ' · 목표 달성') :
        '후보 ' + job.clips.length;
      setStatus(progress, goal + ' · 신규 원본 ' + job.downloaded + ' · 기존 ' + job.reused +
        ' · 전달용 ' + job.clips.filter(c => !c.flags?.length).length + ' · 검수 필요 ' + job.clips.filter(c => c.flags?.length).length +
        ' · 예고 제외 ' + (job.promo_skipped || 0) + ' · 실패 ' + job.failed, (missing > 0 || job.failed) ? 'error' : 'ok');
      run.disabled = loading;
    } catch(e) {
      if (id === batch) { run.disabled = loading; setStatus(progress, e.message, 'error'); }
    }
  }

  run.onclick = async () => {
    if (!input.value.trim() || run.disabled || loading) return;
    if (kind.value === 'channel' && (!count.reportValidity() || !count.value)) return;
    run.disabled = true;
    try {
      const job = await api('/automation', {method:'POST', body:JSON.stringify({
        kind:kind.value, value:input.value, count:kind.value === 'channel' ? Number(count.value) : 10
      })});
      batch = job.batch;
      localStorage.setItem('emolabel_integrated_job', batch);
      list.replaceChildren();
      await refresh(batch);
    } catch(e) { run.disabled = false; setStatus(progress, e.message, 'error'); }
  };
}
