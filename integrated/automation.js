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

  async function openCandidate(id, n, clip) {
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
      if (existing) {
        setStatus(el.status, existing.annotated ? '이미 저장된 구간입니다.' : '이미 추출된 구간입니다.');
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
        setStatus(progress, job.total ? '검수 클립 ' + job.n + ' / ' + job.total + '개 · ' + phase : phase, 'busy');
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
        b.onclick = () => openCandidate(id, n, clip);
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
