// Appended at response time. All manual editing, prelabeling and saving use app.js.
{
  if (typeof document !== 'undefined' && document.head && typeof document.head.append === 'function') {
    const cssLink = document.createElement('link');
    cssLink.rel = 'stylesheet';
    cssLink.href = '/integrated/automation.css';
    document.head.append(cssLink);
  }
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

  const detailBar = document.createElement('div');
  detailBar.className = 'emo-subbar';
  detailBar.innerHTML =
    '<button type="button" class="emo-btn-sm" data-role="toggle-detail" aria-expanded="false" aria-controls="emo-detail-panel">모델 상세 확률 보기</button>' +
    '<span data-role="detail-brief" style="color:#475569">클립을 선택하면 모델별 확률 분포를 확인할 수 있습니다.</span>';
  const detailPanel = document.createElement('section');
  detailPanel.id = 'emo-detail-panel';
  detailPanel.className = 'emo-detail-panel';
  detailPanel.setAttribute('aria-label', '모델별 감정 확률 상세');
  detailPanel.hidden = true;
  if (typeof summary.after === 'function') {
    summary.after(detailBar);
    detailBar.after(detailPanel);
  }

  const filterBar = document.createElement('div');
  filterBar.className = 'emo-subbar';
  filterBar.hidden = true;
  const statsPanel = document.createElement('section');
  statsPanel.id = 'emo-stats-panel';
  statsPanel.className = 'emo-stats-panel';
  statsPanel.setAttribute('aria-label', '배치 분석 통계');
  statsPanel.hidden = true;
  let statsOpen = false;
  if (typeof panel.after === 'function') {
    panel.after(filterBar);
    filterBar.after(statsPanel);
  }

  const setup = {text:'확인 중', audio:'확인 중'};
  let displayed = null, currentButton = null, currentClipIndex = null;
  let currentJob = null, activeFilter = 'all', showExtras = false, autoAdvance = true;
  let lastDetail = null, activeSave = null, statsSeq = 0, pollAttempts = 0;

  const PROB_CATEGORIES = [
    ['happy', '기쁨'], ['angry', '분노'], ['sad', '슬픔'], ['neutral', '중립'], ['other', '기타(Other)'],
  ];
  const REASON_LABELS = Object.freeze({
    model_disagreement:'음성·텍스트 불일치', gender_uncertain:'성별 신뢰도 낮음',
    gender_f0_fallback:'성별 모델 미사용(F0 대체)', gender_failed:'성별 분석 실패',
    no_transcript:'대사 없음', asr_empty:'음성 인식 결과 없음', asr_failed:'음성 인식 실패',
    invalid_transcript_encoding:'대사 인코딩 오류', no_audio:'오디오 없음',
    audio_too_short:'오디오 길이 부족', digital_silence:'무음 구간', decode_failed:'오디오 디코딩 실패',
    emotion_failed:'감정 분석 실패', worker_failed:'분류 워커 오류',
    audio_failed:'음성 감정 실패', text_failed:'텍스트 감정 실패',
    audio_abstained:'음성 감정 보류', text_abstained:'텍스트 감정 보류', combined_abstained:'통합 감정 보류',
    combined_unresolved:'통합 감정 미확정', audio_unresolved:'음성 감정 미확정',
    'audio:unsupported_emotion':'음성 4종 외 감정', 'text:unsupported_emotion':'텍스트 4종 외 감정',
    'combined:unsupported_emotion':'통합 4종 외 보류', 'audio:tied_scores':'음성 감정 동점',
    'text:tied_scores':'텍스트 감정 동점', 'combined:tied_scores':'통합 감정 동점',
    'combined:missing_valid_scores':'통합 분석값 부족',
    'audio:model_not_configured':'음성 모델 미설정', 'text:model_not_configured':'텍스트 모델 미설정',
    'audio:invalid_configuration':'음성 모델 설정 오류', 'text:invalid_configuration':'텍스트 모델 설정 오류',
    'audio:timeout':'음성 모델 시간 초과', 'text:timeout':'텍스트 모델 시간 초과',
    'audio:missing_input':'음성 입력 누락', 'text:missing_input':'텍스트 입력 누락',
  });

  const hasReason = k => Object.prototype.hasOwnProperty.call(REASON_LABELS, k);
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const fmtInt = v => (typeof v === 'number' && Number.isFinite(v) ? String(Math.trunc(v)) : '0');
  const fmtPct = v => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(1) + '%' : '측정 불가');
  const fmtSec = v => (typeof v === 'number' && Number.isFinite(v) ? v.toFixed(2) + '초' : '측정 불가');

  function cancelAutoAdvance() {
    if (activeSave) activeSave.cancelled = true;
  }

  function validProbs(probs) {
    if (!probs || typeof probs !== 'object') return null;
    let sum = 0;
    for (const k of ['neutral', 'angry', 'sad', 'happy', 'other']) {
      const v = probs[k];
      if (typeof v !== 'number' || !Number.isFinite(v) || v < 0 || v > 1) return null;
      sum += v;
    }
    return Math.abs(sum - 1) <= 0.002 ? probs : null;
  }

  function formatReasons(reasons) {
    if (!Array.isArray(reasons) || !reasons.length) return '';
    const labels = [];
    for (const code of reasons) {
      const text = hasReason(code) ? REASON_LABELS[code] : '';
      if (text && !labels.includes(text)) labels.push(text);
    }
    return labels.join(', ');
  }

  function formatReference(ref) {
    if (!ref?.label) return '';
    const mod = ref.modality === 'audio' ? '음성' : ref.modality === 'text' ? '텍스트' : '';
    return mod ? '참고(' + mod + ' 단독): ' + (state.emotionLabel?.[ref.label] || ref.label) : '';
  }

  function describe(p) {
    if (p?.reason === 'unsupported_emotion') {
      return p.native ? '원분류 1위 ' + p.native : '보류 (4종 외 합산 최고)';
    }
    if (p?.reason === 'tied_scores') return '보류 (동점)';
    if (p?.reason === 'missing_valid_scores') return '보류 (분석값 부족)';
    const names = {missing:'설정 필요', failed:'분석 실패', pending:'미분석', abstained:'판단 보류'};
    return state.emotionLabel?.[p?.label] || p?.label || names[p?.status] || '미확정';
  }

  function renderModelCard(title, part, plainNote = '') {
    const status = part?.status || 'pending';
    const badgeClass = status === 'ok' ? 'is-ok' : (status === 'abstained' ? 'is-warn' : 'is-err');
    const probs = (status === 'ok' || status === 'abstained') ? validProbs(part?.probabilities) : null;
    let bodyHtml = '';
    if (probs) {
      const entries = PROB_CATEGORIES.map(([k, label]) => ({key: k, label, val: probs[k]}));
      const sorted = [...entries].sort((a, b) => b.val - a.val);
      const topVal = sorted[0].val;
      const gap = (sorted[0].val - sorted[1].val) * 100;
      const isTied = part?.reason === 'tied_scores' || Math.abs(sorted[0].val - sorted[1].val) <= 1e-8;
      bodyHtml = '<div class="emo-bar-list">' + entries.map(item => {
        const isTop = !isTied && Math.abs(item.val - topVal) <= 1e-8;
        const pct = (item.val * 100).toFixed(1);
        const rowCls = 'emo-bar-row' + (isTop ? ' is-top' : '') + (item.key === 'other' ? ' is-other' : '');
        return `<div class="${rowCls}"><span>${esc(item.label)}${isTop ? ' (1위)' : ''}</span>` +
          `<div class="emo-bar-track" aria-hidden="true"><div class="emo-bar-fill" style="width:${pct}%"></div></div>` +
          `<span class="emo-bar-pct">${pct}%</span></div>`;
      }).join('') + '</div>' +
      `<div class="emo-meta-line">1·2위 점수 차: ${isTied ? '동점 (0.0%p · 보류)' : '+' + gap.toFixed(1) + '%p'}` +
      (part?.reason === 'unsupported_emotion' ? ' · 기타(Other) 최고점으로 추천 보류' : '') + '</div>';
    } else {
      const msg = status === 'missing' ? '모델 미설정 — 확률 점수 없음' :
        status === 'failed' ? '분석 실패 — 확률 점수 없음' :
        status === 'pending' ? '미분석 — 확률 점수 없음' : '유효한 확률 점수 없음';
      bodyHtml = `<div class="emo-empty">${esc(msg)}</div>`;
    }
    if (plainNote) bodyHtml += `<div class="emo-meta-line">${esc(plainNote)}</div>`;
    return `<div class="emo-card"><div class="emo-card-head"><span>${esc(title)}</span>` +
      `<span class="emo-badge ${badgeClass}">${esc(describe(part))}</span></div>${bodyHtml}</div>`;
  }

  function formatGenderScoreLine(gender, gp) {
    let line = '성별 · audEERING: ' + (state.genderLabel?.[gender] || gender || '미확정');
    if (gp && Number.isFinite(gp.female) && Number.isFinite(gp.male)) {
      line += ` (여성 ${(gp.female * 100).toFixed(1)}% · 남성 ${(gp.male * 100).toFixed(1)}%` +
        (Number.isFinite(gp.child) ? ` · 아동 ${(gp.child * 100).toFixed(1)}%` : '') + ')';
    } else {
      line += ' (예측 점수 없음)';
    }
    return line;
  }

  function renderDetailPanel() {
    const brief = typeof detailBar.querySelector === 'function' && detailBar.querySelector('[data-role="detail-brief"]');
    if (!lastDetail) {
      if (brief) brief.textContent = '클립을 선택하면 모델별 확률 분포를 확인할 수 있습니다.';
      detailPanel.innerHTML = '<div class="emo-empty">선택된 클립의 분석 정보가 없습니다.</div>';
      return;
    }
    const {models, gender, genderProbs, reasons} = lastDetail;
    const left = models?.text?.label, right = models?.audio?.label;
    const agreementText = left && right ? (left === right ? '음성·텍스트 일치' : '음성·텍스트 불일치 · 검수 필요') :
      (models?.combined?.reference ? formatReference(models.combined.reference) + ' (통합 보류)' : '단일/미확정 상태');
    if (brief) brief.textContent = agreementText + (reasons?.length ? ' · 사유: ' + formatReasons(reasons) : '');
    const refNote = models?.combined?.reference
      ? formatReference(models.combined.reference) + ' (통합 추천 아님 · 직접 검수 필요)'
      : (left && right ? (left === right ? '음성·텍스트 감정 일치' : '음성·텍스트 감정 불일치 · 검수 필요') : '');
    detailPanel.innerHTML =
      '<div class="emo-cards-grid">' +
        renderModelCard('음성 · emotion2vec+ Base', models?.audio) +
        renderModelCard('텍스트 · HowRU-KoELECTRA', models?.text) +
        renderModelCard('통합 · mean-v1 (50:50 평균)', models?.combined, refNote) +
      '</div>' +
      `<div class="emo-note">${esc(formatGenderScoreLine(gender, genderProbs))}</div>` +
      '<div class="emo-note">※ 모델 출력 점수는 softmax 확률 분포이며, 실제 정답률(Accuracy)이 아닙니다.</div>';
  }

  detailBar.onclick = e => {
    const btn = e?.target?.closest?.('[data-role="toggle-detail"]');
    if (!btn) return;
    detailPanel.hidden = !detailPanel.hidden;
    btn.setAttribute?.('aria-expanded', String(!detailPanel.hidden));
    btn.textContent = detailPanel.hidden ? '모델 상세 확률 보기' : '모델 상세 확률 접기';
    if (!detailPanel.hidden) renderDetailPanel();
  };

  function clearAnalysis() {
    displayed = null;
    currentButton = null;
    currentClipIndex = null;
    lastDetail = null;
    values.gender.textContent = '대기';
    values.text.textContent = setup.text;
    values.audio.textContent = setup.audio;
    values.combined.textContent = '클립 선택 대기';
    renderDetailPanel();
  }

  function showAnalysis(models, gender, genderProbs = null, reasons = null) {
    displayed = state.clipId;
    values.gender.textContent = state.genderLabel[gender] || '미확정';
    values.text.textContent = describe(models?.text);
    values.audio.textContent = describe(models?.audio);
    const left = models?.text?.label, right = models?.audio?.label;
    const refText = formatReference(models?.combined?.reference);
    values.combined.textContent = describe(models?.combined) +
      (left && right ? (left === right ? ' · 일치' : ' · 불일치, 검수 필요') :
       refText ? ' · ' + refText + ' · 검수 필요' : '');
    lastDetail = {models, gender, genderProbs: genderProbs || models?.gender_probs || null, reasons};
    renderDetailPanel();
  }

  clearAnalysis();
  api('/team/models').then(m => {
    for (const k of ['text','audio']) setup[k] =
      ({configured:'설정됨',missing:'설정 필요',invalid:'파일 확인 필요'})[m[k]] || '확인 필요';
  }).catch(() => { setup.text = setup.audio = '설정 확인 실패'; })
    .finally(() => { if (!state.clipId && !displayed) clearAnalysis(); });

  function matchesFilter(clip, filterKey) {
    if (clip.discarded) return false;
    if (filterKey === 'all') return true;
    if (filterKey === 'unsaved') return !clip.saved;
    if (filterKey === 'saved') return !!clip.saved;
    if (filterKey === 'review') return clip.team_status === 'review' || !!(clip.flags?.length);
    if (filterKey === 'disagreement') {
      return !!(clip.review_reasons?.includes('model_disagreement')) ||
        Boolean(clip.models?.text?.label && clip.models?.audio?.label && clip.models.text.label !== clip.models.audio.label);
    }
    if (filterKey === 'error') return clip.team_status === 'error';
    return true;
  }

  function renderComparisonCard(c) {
    const compLine = (name, m) => {
      if (!m) return '';
      const rate = m.recommended_count > 0 ? `${fmtInt(m.matched_count)}/${fmtInt(m.recommended_count)} (${fmtPct(m.match_rate_pct)})` : '측정 불가 (유효 추천 0건)';
      const cov = c.tracked_saved_count > 0 ? fmtPct(m.coverage_pct) : '측정 불가';
      return `<li><span>${esc(name)} 일치율 / 커버리지</span><span class="emo-kv-val">${esc(rate)} · ${esc(cov)}</span></li>`;
    };
    const ov = c.combined_override || {};
    const ovText = ov.recommended_count > 0 ? `${fmtInt(ov.overridden_count)}/${fmtInt(ov.recommended_count)} (${fmtPct(ov.override_rate_pct)})` : '측정 불가 (유효 추천 0건)';
    return '<div class="emo-card"><div class="emo-card-head"><span>AI 추천 vs 검수자 확정 비교</span>' +
      `<span class="emo-badge">추적 ${fmtInt(c.tracked_saved_count)}건</span></div>` +
      '<ul class="emo-kv-list">' +
        `<li><span>추적 가능 저장 / 미추적 제외</span><span class="emo-kv-val">${fmtInt(c.tracked_saved_count)} / ${fmtInt(c.untracked_saved_count)}건</span></li>` +
        compLine('음성 모델', c.audio) + compLine('텍스트 모델', c.text) + compLine('통합 모델', c.combined) +
        `<li><span>통합 추천 수정률</span><span class="emo-kv-val">${esc(ovText)}</span></li>` +
      '</ul>' +
      '<div class="emo-meta-line">※ 독립 정답 기반 Accuracy가 아닌 검수자 확정 결과와의 일치율입니다. 실제 검수 이력이 확인된 현재 배치 저장 건만 집계합니다.</div></div>';
  }

  function renderStatsPanel(stats) {
    if (!stats) {
      statsPanel.innerHTML = '<div class="emo-empty">현재 배치의 통계 데이터가 없습니다.</div>';
      return;
    }
    const b = stats.basic || {}, a = stats.ai || {}, p = stats.performance || {}, c = stats.comparison || {};
    const ed = a.emotion_distribution || {}, gd = a.gender_distribution || {}, ma = a.model_agreement || {}, tr = a.transcript || {};
    const reasonsEntries = Object.entries(a.review_reasons?.counts || {});
    const reasonHtml = reasonsEntries.length
      ? reasonsEntries.map(([k, v]) => `<li><span>${esc(hasReason(k) ? REASON_LABELS[k] : k)}</span><span class="emo-kv-val">${fmtInt(v)}건</span></li>`).join('')
      : '<li><span>발생한 검수 사유 없음</span><span class="emo-kv-val">0건</span></li>';
    const maText = ma.eligible_count > 0 ? `${fmtInt(ma.agreed_count)}/${fmtInt(ma.eligible_count)} (${fmtPct(ma.agreement_rate_pct)})` : '측정 불가';
    statsPanel.innerHTML =
      '<div class="emo-stats-grid">' +
        '<div class="emo-card"><div class="emo-card-head"><span>기본 통계</span>' +
          `<span class="emo-badge is-ok">진행률 ${esc(fmtPct(b.review_progress_pct))}</span></div>` +
          '<ul class="emo-kv-list">' +
            `<li><span>전체 클립</span><span class="emo-kv-val">${fmtInt(b.total_clips)}개</span></li>` +
            `<li><span>정상 분석</span><span class="emo-kv-val">${fmtInt(b.ok_count)}개</span></li>` +
            `<li><span>추가 검수 필요</span><span class="emo-kv-val">${fmtInt(b.review_needed_count)}개</span></li>` +
            `<li><span>분석 실패</span><span class="emo-kv-val">${fmtInt(b.error_count)}개</span></li>` +
            `<li><span>저장 완료 / 미검수</span><span class="emo-kv-val">${fmtInt(b.saved_count)} / ${fmtInt(b.unsaved_count)}개</span></li>` +
          '</ul></div>' +
        '<div class="emo-card"><div class="emo-card-head"><span>AI 분석 통계</span>' +
          `<span class="emo-badge">일치율 ${esc(fmtPct(ma.agreement_rate_pct))}</span></div>` +
          '<ul class="emo-kv-list">' +
            `<li><span>감정 (기쁨/분노/슬픔/중립)</span><span class="emo-kv-val">${fmtInt(ed.happy)} / ${fmtInt(ed.angry)} / ${fmtInt(ed.sad)} / ${fmtInt(ed.neutral)}</span></li>` +
            `<li><span>미확정 (보류/실패/미설정)</span><span class="emo-kv-val">${fmtInt(ed.abstained)} / ${fmtInt(ed.failed)} / ${fmtInt(ed.missing)} (${esc(fmtPct(a.unresolved_emotion_rate_pct))})</span></li>` +
            `<li><span>성별 (여성/남성/미확정)</span><span class="emo-kv-val">${fmtInt(gd.female)} / ${fmtInt(gd.male)} / ${fmtInt(gd.unknown)}</span></li>` +
            `<li><span>음성·텍스트 일치 (양측 유효 기준)</span><span class="emo-kv-val">${esc(maText)}</span></li>` +
            `<li><span>기존 전사문 재사용률 / Whisper 실행</span><span class="emo-kv-val">${esc(fmtPct(tr.reuse_rate_pct))} / ${fmtInt(tr.whisper_count)}건</span></li>` +
          '</ul></div>' +
        '<div class="emo-card"><div class="emo-card-head"><span>처리 성능 통계</span>' +
          `<span class="emo-badge">클립 평균 ${esc(fmtSec(p.avg_total_s))}</span></div>` +
          '<ul class="emo-kv-list">' +
            `<li><span>음성 추출 평균 (n=${fmtInt(p.sample_counts?.decode)})</span><span class="emo-kv-val">${esc(fmtSec(p.avg_decode_s))}</span></li>` +
            `<li><span>ASR 평균 (n=${fmtInt(p.sample_counts?.asr)})</span><span class="emo-kv-val">${esc(fmtSec(p.avg_asr_s))}</span></li>` +
            `<li><span>성별 분석 평균 (n=${fmtInt(p.sample_counts?.gender)})</span><span class="emo-kv-val">${esc(fmtSec(p.avg_gender_s))}</span></li>` +
            `<li><span>감정 분석 평균 (n=${fmtInt(p.sample_counts?.emotion)})</span><span class="emo-kv-val">${esc(fmtSec(p.avg_emotion_s))}</span></li>` +
            `<li><span>클립별 누적 시간 / 실제 전체 경과</span><span class="emo-kv-val">${esc(fmtSec(p.sum_clip_total_s))} / ${esc(fmtSec(p.wall_elapsed_s))}</span></li>` +
          '</ul></div>' +
        '<div class="emo-card"><div class="emo-card-head"><span>검수 사유 빈도</span><span class="emo-badge">다중 집계</span></div>' +
          `<ul class="emo-kv-list">${reasonHtml}</ul></div>` +
        renderComparisonCard(c) +
      '</div>';
  }

  function syncAuxiliaryVisibility() {
    const hasBatch = Boolean(!panel.hidden && currentJob && Array.isArray(currentJob.clips));
    filterBar.hidden = !hasBatch;
    statsPanel.hidden = !(hasBatch && statsOpen);
  }

  function resetBatchPanels() {
    cancelAutoAdvance();
    currentJob = null;
    currentClipIndex = null;
    showExtras = false;
    statsOpen = false;
    syncAuxiliaryVisibility();
    renderStatsPanel(null);
  }

  function renderFilterBar() {
    if (!currentJob || !Array.isArray(currentJob.clips)) {
      syncAuxiliaryVisibility();
      return;
    }
    const clips = currentJob.clips.filter(c => !c.discarded);
    const total = clips.length;
    const saved = clips.filter(c => c.saved).length;
    const pct = total > 0 ? (saved / total * 100).toFixed(1) + '%' : '측정 불가';
    const filters = [
      ['all', '전체'], ['unsaved', '미검수'], ['review', 'AI 확인 필요'],
      ['disagreement', '감정 불일치'], ['error', '분석 실패'], ['saved', '저장 완료'],
    ];
    const chipsHtml = filters.map(([key, label]) => {
      const cnt = clips.filter(c => matchesFilter(c, key)).length;
      const isAct = activeFilter === key;
      return `<button type="button" class="emo-chip${isAct ? ' is-active' : ''}" data-filter="${key}" aria-pressed="${isAct}">${label} (${cnt})</button>`;
    }).join('');
    filterBar.innerHTML =
      `<span><strong>검수 진행:</strong> ${saved} / ${total} (${pct})</span>` +
      `<div style="display:flex;gap:4px;flex-wrap:wrap">${chipsHtml}</div>` +
      '<div style="display:flex;gap:4px;align-items:center;flex-wrap:wrap">' +
        '<button type="button" class="emo-btn-sm" data-nav="prev">이전</button>' +
        '<button type="button" class="emo-btn-sm" data-nav="next">다음</button>' +
        '<button type="button" class="emo-btn-sm" data-nav="next-unsaved">다음 미검수</button>' +
        `<label style="display:inline-flex;align-items:center;gap:4px;font-size:12px"><input type="checkbox" data-role="auto-advance"${autoAdvance ? ' checked' : ''}> 저장 후 자동 이동</label>` +
        `<button type="button" class="emo-btn-sm" data-role="toggle-stats" aria-expanded="${statsOpen}" aria-controls="emo-stats-panel">${statsOpen ? '배치 통계 접기' : '배치 통계 보기'}</button>` +
      '</div>';
    syncAuxiliaryVisibility();
  }

  function getFilteredEntries() {
    if (!currentJob || !Array.isArray(currentJob.clips)) return [];
    const out = [];
    currentJob.clips.forEach((clip, origIdx) => {
      if (matchesFilter(clip, activeFilter)) out.push({clip, origIdx});
    });
    return out;
  }

  function findNextUnsavedIndex(afterIndex) {
    if (!currentJob || !Array.isArray(currentJob.clips) || !currentJob.clips.length) return -1;
    const entries = getFilteredEntries();
    const remaining = entries.filter(e => !e.clip.saved);
    return (remaining.find(e => afterIndex == null || e.origIdx > afterIndex) || remaining[0])?.origIdx ?? -1;
  }

  function findButtonByOrigIndex(origIdx) {
    if (typeof list.querySelector === 'function') {
      const found = list.querySelector(`[data-orig-index="${origIdx}"]`);
      if (found) return found;
    }
    return null;
  }

  function openByOrigIndex(origIdx) {
    if (!currentJob || origIdx < 0 || origIdx >= currentJob.clips.length) return;
    const jobBatch = currentJob.batch || batch;
    if (!showExtras && currentJob.target && origIdx >= currentJob.target) {
      showExtras = true;
      renderCandidateList();
    }
    const clip = currentJob.clips[origIdx];
    return openCandidate(jobBatch, origIdx, clip, findButtonByOrigIndex(origIdx));
  }

  filterBar.onclick = e => {
    const target = e?.target;
    if (!target) return;
    const fBtn = target.closest?.('[data-filter]');
    if (fBtn) {
      cancelAutoAdvance();
      activeFilter = fBtn.getAttribute('data-filter') || 'all';
      renderFilterBar();
      renderCandidateList();
      if (typeof filterBar.querySelector === 'function') {
        filterBar.querySelector(`[data-filter="${activeFilter}"]`)?.focus?.();
      }
      return;
    }
    const navBtn = target.closest?.('[data-nav]');
    if (navBtn) {
      const mode = navBtn.getAttribute('data-nav');
      if (activeSave) {
        if (mode !== 'prev') activeSave.requested = true;
        return;
      }
      const entries = getFilteredEntries();
      if (mode === 'next-unsaved') {
        const idx = findNextUnsavedIndex(currentClipIndex);
        if (idx >= 0) openByOrigIndex(idx);
        else setStatus(progress, '미검수 후보가 없습니다.', 'ok');
        return;
      }
      if (!entries.length) {
        setStatus(progress, '조건에 맞는 후보가 없습니다.', 'ok');
        return;
      }
      const pos = entries.findIndex(item => item.origIdx === currentClipIndex);
      const nextPos = mode === 'prev' ? (pos > 0 ? pos - 1 : entries.length - 1) : (pos >= 0 ? (pos + 1) % entries.length : 0);
      openByOrigIndex(entries[nextPos].origIdx);
      return;
    }
    const statsBtn = target.closest?.('[data-role="toggle-stats"]');
    if (statsBtn) {
      statsOpen = !statsOpen;
      syncAuxiliaryVisibility();
      statsBtn.setAttribute?.('aria-expanded', String(statsOpen));
      statsBtn.textContent = statsOpen ? '배치 통계 접기' : '배치 통계 보기';
      if (statsOpen) renderStatsPanel(currentJob?.stats);
    }
  };
  filterBar.onchange = e => {
    if (e?.target?.getAttribute?.('data-role') === 'auto-advance') {
      autoAdvance = !!e.target.checked;
      if (!autoAdvance) cancelAutoAdvance();
    }
  };

  function refreshStatsOnly(id) {
    if (!id || id !== batch) return;
    const seq = ++statsSeq;
    api('/automation/' + encodeURIComponent(id) + '/stats').then(stats => {
      if (seq !== statsSeq || id !== batch || !currentJob) return;
      currentJob = {...currentJob, stats};
      if (!statsPanel.hidden) renderStatsPanel(stats);
    }).catch(() => {
      if (seq !== statsSeq || id !== batch || statsPanel.hidden) return;
      setStatus(progress, '통계 갱신에 실패했습니다. 다시 열어 확인하세요.', 'error');
    });
  }

  // Extend the manual flow without changing the lab's files or save handler.
  const labReset = resetLabelPanel, labPrelabel = prelabel;
  let reviewing = null;
  if (typeof discardClip === 'function') {
    const manualDiscard = discardClip;
    discardClip = async function() {
      if (activeSave || loading || state.busy || !state.clipId) return;
      const ref = reviewing;
      if (!ref || ref.key !== state.clipId) return manualDiscard();
      const {id, n, key} = ref;
      if (id !== batch || currentJob?.clips[n]?.clip_id !== key) {
        setStatus(el.extractStatus, '현재 작업에서 구간을 다시 열어주세요.', 'error');
        return;
      }
      state.busy = true;
      el.discardBtn.disabled = true;
      cancelAutoAdvance();
      try {
        const result = await api('/automation/' + encodeURIComponent(id) + '/discard/' + n +
          '/' + encodeURIComponent(key), {method:'POST',body:'{}'});
        if (!result.discarded || result.clip_id !== key) throw Error('폐기 상태를 확인하세요.');
        if (batch !== id || state.clipId !== key) return;
        currentJob.clips.forEach(c => { if (c.clip_id === key) c.discarded = true; });
        state.ws?.pause?.();
        resetLabelPanel();
        renderFilterBar();
        renderCandidateList();
        refreshStatsOnly(id);
        setStatus(progress, '구간 폐기 완료', 'ok');
        try { await refreshClipList(); }
        catch { setStatus(el.extractStatus, '폐기 완료 · 구간 목록 새로고침 실패', 'error'); }
      } catch (err) {
        setStatus(el.extractStatus, err.message, 'error');
        return;
      } finally {
        state.busy = false;
        el.discardBtn.disabled = false;
      }
      if (id !== batch || state.clipId) return;
      const next = findNextUnsavedIndex(n);
      if (next >= 0) return openByOrigIndex(next);
      setStatus(progress, '폐기 완료 · 현재 필터에 미검수 후보가 없습니다.', 'ok');
    };
  }
  // init awaits /api/config before binding the save button. Wait for the
  // original handler's finally block, including its asynchronous list refresh.
  if (typeof saveAnnotation === 'function') {
    const labSave = saveAnnotation;
    saveAnnotation = async function(...args) {
      if (activeSave || state.busy || loading || !state.clipId) return;
      const save = {batch, index: currentClipIndex, key: state.clipId};
      activeSave = save;
      try {
        await labSave.apply(this, args);
      } finally {
        activeSave = null;
      }
      if (!save.saved || save.cancelled || !(autoAdvance || save.requested) ||
          batch !== save.batch || currentClipIndex !== save.index || state.clipId ||
          !currentJob?.clips[save.index]?.saved) return;
      const next = findNextUnsavedIndex(save.index);
      if (next >= 0) return openByOrigIndex(next);
      setStatus(progress, '현재 필터에 미검수 후보가 없습니다.', 'ok');
    };
  }
  resetLabelPanel = function() {
    reviewing = null;
    const savedClipId = state.clipId;
    const saved = displayed && displayed === savedClipId &&
      el.saveStatus.textContent === savedClipId + ' 저장 완료';
    const label = saved && getRadio('emotion');
    const savedIndex = currentClipIndex;
    const savedButton = currentButton;
    labReset();
    if (!saved) { clearAnalysis(); return; }
    const confirmation = ' · 저장 완료 ' + (state.emotionLabel[label] || label);
    values.combined.textContent += confirmation;
    if (savedButton) savedButton.textContent = '✓ ' + savedButton.textContent + confirmation;
    const targetClip = currentJob && savedIndex != null ? currentJob.clips[savedIndex] : null;
    if (targetClip && (!targetClip.clip_id || targetClip.clip_id === savedClipId)) {
      const nextClips = currentJob.clips.map((c, idx) => idx === savedIndex ? {...c, saved: true, confirmed: label} : c);
      currentJob = {...currentJob, clips: nextClips};
      currentClipIndex = savedIndex;
      renderFilterBar();
      renderCandidateList();
      refreshStatsOnly(currentJob.batch || batch);
      if (activeSave?.key === savedClipId) activeSave.saved = true;
    }
  };
  prelabel = async function(key) {
    cancelAutoAdvance();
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
      showAnalysis(models, gender, models?.gender_probs || null);
      if (!getRadio('emotion') && models.combined?.label) {
        setRadio('emotion', models.combined.label);
        updateSaveEnabled();
      }
    } catch (e) {
      if (state.clipId === key) {
        const msg = e?.message && e.message.includes('진행 중') ? e.message : '분석 실패';
        values.combined.textContent = msg + ' · 직접 검수';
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
    syncAuxiliaryVisibility();
    if (!panel.hidden && batch && !run.disabled && !loading) refresh(batch);
  };

  function waitForWaveReady(ws) {
    if (ws.getDuration()) return Promise.resolve();
    return new Promise((resolve, reject) => {
      let settled = false;
      const finish = (fn, arg) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        fn(arg);
      };
      const timer = setTimeout(() => finish(reject, new Error('파형 로딩 시간 초과')), 15000);
      ws.once('ready', () => finish(resolve));
      if (typeof ws.once === 'function') {
        ws.once('error', () => finish(reject, new Error('파형 로딩 실패')));
      }
    });
  }

  async function applyTeamReview(id, n, clip, button, ws, start, end) {
    state.busy = true;
    el.extractBtn.disabled = true;
    try {
      setStatus(el.extractStatus, '검수 준비 중…', 'busy');
      const result = await api('/automation/' + encodeURIComponent(id) + '/review/' + n, {method:'POST', body:'{}'});
      if (id !== batch || ws !== state.ws || state.clipId) return;
      if (!state.region || Math.abs(state.region.start - start) > .001 || Math.abs(state.region.end - end) > .001) {
        throw new Error('구간이 바뀌었습니다. 후보를 다시 선택하세요.');
      }
      state.pendingOverwrite = false;
      el.extractBtn.textContent = EXTRACT_TEXT;
      state.clipId = result.clip_id;
      reviewing = {id, n, key: result.clip_id};
      openLabelPanel(result.clip_id);
      showAnalysis(result.models, result.gender, result.gender_probs, result.review_reasons);
      currentClipIndex = n;
      currentButton = button || findButtonByOrigIndex(n);
      el.transcript.value = result.transcript || '';
      el.asrInfo.textContent = result.transcript ? 'faster-whisper' : '대사 확인 필요';
      setRadio('gender', result.gender || 'unknown');
      setRadio('emotion', result.emotion || null);
      const refText = formatReference(result.models?.combined?.reference);
      const reasonText = formatReasons(result.review_reasons);
      el.genderInfo.textContent = 'AI 예측 · ' + (state.genderLabel[result.gender] || '미확정') +
        ' · ' + (state.emotionLabel[result.emotion] || describe(result.models?.combined)) +
        (refText ? ' · ' + refText : '') +
        (reasonText ? ' · 검수 사유: ' + reasonText : result.disagreement ? ' · 음성·텍스트 불일치' : '');
      renderQC(result.qc);
      updateSaveEnabled();
      setStatus(el.extractStatus, result.needs_config ? '감정 모델 설정 필요 · 직접 입력 가능합니다.' :
        clip.team_status === 'error' ? '분석 실패 · 직접 입력하세요.' :
        'AI 예측을 검토한 뒤 저장하세요.', clip.team_status === 'error' ? 'error' : 'ok');
    } finally {
      state.busy = false;
      el.extractBtn.disabled = !state.region;
    }
  }

  async function openCandidate(id, n, clip, button) {
    if (clip.discarded || loading || state.busy || !state.config || id !== batch) return;
    if (state.clipId && !confirm('저장하지 않은 현재 입력을 닫고 다른 구간을 여시겠습니까?')) return;
    cancelAutoAdvance();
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
      await waitForWaveReady(ws);
      if (state.ws !== ws || state.busy || state.clipId) return;
      const start = clip.start_ms / 1000, end = clip.end_ms / 1000;
      setRegionBounds(start, end);
      ws.setTime(start);
      if (!state.region || Math.abs(state.region.start - start) > .001 ||
          Math.abs(state.region.end - end) > .001) throw new Error('구간 시각을 확인하세요.');
      const existing = state.video.clips.find(c => c.start_s === start && c.end_s === end);
      if (clip.team_status && !existing?.annotated && !clip.saved) {
        await applyTeamReview(id, n, clip, button, ws, start, end);
        return;
      }
      if (existing || clip.saved) {
        currentClipIndex = n;
        if (clip.models) {
          showAnalysis(clip.models, clip.gender, clip.gender_probs, clip.review_reasons);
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

  function buildCandidateButton(id, origIdx, clip) {
    const b = document.createElement('button');
    b.type = 'button';
    b.setAttribute?.('data-orig-index', String(origIdx));
    if (b.dataset) b.dataset.origIndex = String(origIdx);
    if (origIdx === currentClipIndex && b.className !== undefined) b.className = 'emo-cand-active';
    b.textContent = (clip.saved ? '✓ ' : '') + (clip.title || clip.video_id) + ' · ' +
      fmt(clip.start_ms/1000) + '–' + fmt(clip.end_ms/1000) + '초';
    if (clip.flags?.length) b.textContent += ' · 검수 필요 (' + clip.flags.join(', ') + ')';
    if (clip.team_status === 'error') b.textContent += ' · 분석 실패';
    if (clip.team_status === 'review') {
      const reasonText = formatReasons(clip.review_reasons);
      b.textContent += reasonText ? ' · AI 확인 필요 (' + reasonText + ')' : ' · AI 확인 필요';
    }
    if (clip.models) {
      b.style.whiteSpace = 'pre-line';
      b.style.textAlign = 'left';
      const refText = formatReference(clip.models.combined?.reference);
      b.textContent += '\n' + (state.genderLabel?.[clip.gender] || '성별 미확정') +
        ' · 텍스트 ' + describe(clip.models.text) + ' · 음성 ' + describe(clip.models.audio) +
        ' · 통합 ' + describe(clip.models.combined) + (refText ? ' · ' + refText : '');
      if (clip.confirmed) b.textContent += ' · 저장 완료 ' + (state.emotionLabel?.[clip.confirmed] || clip.confirmed);
    }
    b.onclick = () => openCandidate(id, origIdx, clip, b);
    return b;
  }

  function renderCandidateList() {
    list.replaceChildren();
    if (!currentJob || !Array.isArray(currentJob.clips)) return;
    const jobBatch = currentJob.batch || batch;
    const entries = getFilteredEntries();
    if (!entries.length) {
      const empty = document.createElement('span');
      empty.className = 'emo-empty';
      empty.textContent = '조건에 맞는 후보가 없습니다.';
      list.append(empty);
      return;
    }
    const target = activeFilter === 'all' && !showExtras ? (currentJob.target || 0) : 0;
    const extras = [];
    entries.forEach(({clip, origIdx}, visiblePos) => {
      const b = buildCandidateButton(jobBatch, origIdx, clip);
      if (target && visiblePos >= target) extras.push(b);
      else list.append(b);
    });
    if (extras.length) {
      const more = document.createElement('button');
      more.type = 'button';
      more.textContent = '추가 클립 ' + extras.length + '개 보기';
      more.onclick = () => { showExtras = true; more.remove(); extras.forEach(b => list.append(b)); };
      list.append(more);
    }
    if (displayed && displayed === state.clipId && currentClipIndex != null) {
      currentButton = findButtonByOrigIndex(currentClipIndex) || currentButton;
    }
  }

  async function refresh(id) {
    clearTimeout(pollTimer);
    try {
      const job = await api('/automation/' + encodeURIComponent(id));
      if (batch !== id) return;
      if (job.status === 'failed') {
        resetBatchPanels();
        const messages = {key:'채널 탐색용 YouTube 키를 확인하세요.', input:'입력한 주소를 확인하세요.',
          interrupted:'수집이 중단됐습니다.'};
        throw new Error(messages[job.reason] || '자동 수집 실패 · ' + job.reason);
      }
      if (job.status !== 'complete') {
        run.disabled = true;
        if (++pollAttempts > 3600) throw new Error('수집 대기 시간을 초과했습니다.');
        if (Array.isArray(job.clips) && job.clips.length) {
          currentJob = {...job, batch: job.batch || id};
          renderFilterBar();
          renderCandidateList();
        }
        const readyNote = Array.isArray(job.clips) && job.clips.length ? ' · 완료 후보 ' + job.clips.length + '개' : '';
        const phase = job.status === 'analysis' ? '발화 구간 추출 중…' : '영상 수집 중…';
        setStatus(progress, job.status === 'classifying' ? '성별·감정 분석 ' + job.n + ' / ' + job.total + '개' + readyNote :
          (job.total ? '검수 클립 ' + job.n + ' / ' + job.total + '개 · ' + phase + readyNote : phase + readyNote), 'busy');
        pollTimer = setTimeout(() => refresh(id), 2000);
        return;
      }
      pollAttempts = 0;
      const sameBatch = Boolean(currentJob && (currentJob.batch || id) === id);
      currentJob = {...job, batch: job.batch || id};
      if (!sameBatch) showExtras = false;
      renderFilterBar();
      renderCandidateList();
      if (!statsPanel.hidden) renderStatsPanel(currentJob.stats);
      const target = job.target || 0;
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
    if (!input.value.trim() || run.disabled || loading || activeSave || state.busy) return;
    if (kind.value === 'channel' && (!count.reportValidity() || !count.value)) return;
    run.disabled = true;
    try {
      const job = await api('/automation', {method:'POST', body:JSON.stringify({
        kind:kind.value, value:input.value, count:kind.value === 'channel' ? Number(count.value) : 10
      })});
      batch = job.batch;
      pollAttempts = 0;
      activeFilter = 'all';
      resetBatchPanels();
      localStorage.setItem('emolabel_integrated_job', batch);
      list.replaceChildren();
      await refresh(batch);
    } catch(e) { run.disabled = false; setStatus(progress, e.message, 'error'); }
  };
}
