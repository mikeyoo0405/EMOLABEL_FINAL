// Standalone Node.js unit & click-path regression test for integrated/automation.js.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');

const src = fs.readFileSync(path.join(__dirname, '../integrated/automation.js'), 'utf8');

function makeNode(tag) {
  const attrs = {};
  const children = [];
  const node = {
    tag,
    style: {},
    dataset: {},
    hidden: false,
    className: '',
    textContent: '',
    innerHTML: '',
    siblings: [],
    get children() { return children; },
    setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return attrs[k] ?? null; },
    append(child) {
      children.push(child);
      this.btn = child;
    },
    replaceChildren() {
      children.length = 0;
      this.btn = null;
    },
    after(el) {
      this.siblings.push(el);
    },
    querySelector(sel) {
      if (sel === 'select') return fields.select;
      if (sel === 'textarea') return fields.textarea;
      if (sel === 'input') return fields.input;
      if (sel === 'button') return fields.button;
      if (sel === 'span') return fields.span;
      const m = sel.match(/^\[data-orig-index="(\d+)"\]$/);
      if (m) {
        return children.find(c => c.getAttribute?.('data-orig-index') === m[1]) || null;
      }
      return null;
    },
    get lastElementChild() {
      return list;
    },
  };
  return node;
}

const fields = {
  select: { value: 'urls' },
  textarea: { value: 'https://youtu.be/abcdefghijk' },
  input: { value: '10', parentElement: {}, reportValidity: () => true },
  button: { disabled: false },
  span: { textContent: '' },
};
const list = makeNode('div');
const created = [];
const state = {
  config: {},
  pendingOverwrite: false,
  genderLabel: { female: '여성', male: '남성', unknown: '불명' },
  emotionLabel: { happy: '행복', sad: '슬픔', angry: '분노', neutral: '중립' },
};
const radios = {};
const el = new Proxy({}, { get(o, k) { return o[k] ||= {}; } });
const reviewCalls = [];
let statsRefreshCount = 0;
let currentBatchReply = null;

function freshClips() {
  return [
    {
      video_id: 'aaaaaaaaaaa', clip_id: 'aaaaaaaaaaa_0001000_0004000',
      start_ms: 1000, end_ms: 4000, saved: true, confirmed: 'happy',
      team_status: 'ok', gender: 'female', review_reasons: [],
      models: { text: { status: 'ok', label: 'happy' }, audio: { status: 'ok', label: 'happy' }, combined: { status: 'ok', label: 'happy' } },
    },
    {
      video_id: 'bbbbbbbbbbb', clip_id: 'bbbbbbbbbbb_0002000_0005000',
      start_ms: 2000, end_ms: 5000, saved: false,
      team_status: 'review', gender: 'male', review_reasons: ['model_disagreement'],
      gender_probs: { female: 0.05, male: 0.92, child: 0.03 },
      models: {
        text: { status: 'ok', label: 'sad', probabilities: { happy: 0.1, angry: 0.1, sad: 0.6, neutral: 0.15, other: 0.05 } },
        audio: { status: 'ok', label: 'happy', probabilities: { happy: 0.7, angry: 0.05, sad: 0.1, neutral: 0.1, other: 0.05 } },
        combined: { status: 'ok', label: 'happy', probabilities: { happy: 0.4, angry: 0.075, sad: 0.35, neutral: 0.125, other: 0.05 } },
      },
    },
    {
      video_id: 'ccccccccccc', clip_id: 'ccccccccccc_0003000_0006000',
      start_ms: 3000, end_ms: 6000, saved: false,
      team_status: 'error', gender: 'unknown', review_reasons: ['asr_failed', 'no_transcript'],
      models: { text: { status: 'failed', label: null }, audio: { status: 'failed', label: null }, combined: { status: 'abstained', label: null, reason: 'missing_valid_scores' } },
    },
  ];
}

const statsFixture = {
  batch_id: 'job',
  basic: { total_clips: 3, ok_count: 1, review_needed_count: 1, error_count: 1, saved_count: 1, unsaved_count: 2, review_progress_pct: 33.3 },
  ai: {
    emotion_distribution: { happy: 2, angry: 0, sad: 0, neutral: 0, abstained: 1, failed: 0, missing: 0 },
    gender_distribution: { female: 1, male: 1, unknown: 1 },
    unresolved_emotion_count: 1, unresolved_emotion_rate_pct: 33.3,
    model_agreement: { eligible_count: 2, agreed_count: 1, disagreed_count: 1, agreement_rate_pct: 50.0 },
    review_reasons: { multi_count: true, counts: { model_disagreement: 1, asr_failed: 1, no_transcript: 1 } },
    transcript: { provided_count: 2, whisper_count: 0, missing_count: 1, reuse_rate_pct: 66.7 },
  },
  performance: { avg_total_s: 2.5, avg_decode_s: 0.2, avg_asr_s: null, avg_gender_s: 0.8, avg_emotion_s: 1.5, sample_counts: { total: 2, decode: 2, asr: 0, gender: 2, emotion: 2 }, sum_clip_total_s: 5.0, wall_elapsed_s: 6.1 },
  comparison: {
    tracked_saved_count: 1, untracked_saved_count: 0,
    audio: { recommended_count: 1, matched_count: 1, match_rate_pct: 100.0, coverage_pct: 100.0 },
    text: { recommended_count: 1, matched_count: 1, match_rate_pct: 100.0, coverage_pct: 100.0 },
    combined: { recommended_count: 1, matched_count: 1, match_rate_pct: 100.0, coverage_pct: 100.0 },
    combined_override: { recommended_count: 1, overridden_count: 0, override_rate_pct: 0.0 },
  },
};

let clipsFixture = freshClips();
let nextBatchId = 'job';

const ctx = {
  setTimeout, clearTimeout, state, el, confirm: () => true,
  localStorage: { getItem() {}, setItem() {} },
  resetLabelPanel() { state.clipId = null; },
  getRadio: k => (k === 'emotion' ? 'happy' : 'female'),
  setRadio(k, v) { radios[k] = v; },
  updateSaveEnabled() {},
  renderQC() {},
  openLabelPanel() {},
  setStatus(e, m) { e.textContent = m; },
  fmt: t => t.toFixed(2),
  setRegionBounds(a, b) { state.region = { start: a, end: b }; },
  extractClip: async () => {},
  prelabel: async () => {},
  EXTRACT_TEXT: 'extract',
  document: {
    head: { append() {} },
    createElement(tag) {
      const n = makeNode(tag);
      created.push(n);
      return n;
    },
    querySelector: () => makeNode('div'),
  },
  async api(url) {
    if (url === '/team/models') return { text: 'configured', audio: 'configured' };
    if (url === '/automation') return { batch: nextBatchId };
    if (url === '/automation/job') return currentBatchReply || { batch: 'job', status: 'complete', downloaded: 1, reused: 0, failed: 0, clips: clipsFixture, stats: statsFixture };
    if (url === '/automation/job2') return { batch: 'job2', status: 'failed', reason: 'input' };
    if (url === '/automation/job/stats') {
      statsRefreshCount++;
      return { ...statsFixture, basic: { ...statsFixture.basic, saved_count: 2, unsaved_count: 1, review_progress_pct: 66.7 } };
    }
    if (url.startsWith('/team/manual/')) {
      return { text: { status: 'ok', label: 'sad' }, audio: { status: 'ok', label: 'sad' }, combined: { status: 'ok', label: 'sad' }, gender_probs: { female: 0.88, male: 0.1, child: 0.02 } };
    }
    const m = url.match(/^\/automation\/job\/review\/(\d+)$/);
    if (m) {
      const idx = Number(m[1]);
      reviewCalls.push(idx);
      const c = clipsFixture[idx];
      return {
        clip_id: c.clip_id, gender: c.gender, gender_probs: c.gender_probs || null,
        emotion: c.models.combined.label, transcript: idx === 2 ? '' : '대사',
        review_reasons: c.review_reasons, disagreement: c.review_reasons.includes('model_disagreement'),
        models: c.models, qc: {},
      };
    }
    throw new Error('unexpected api: ' + url);
  },
  async loadVideo() {
    state.clipId = null;
    const parts = el.urlInput.value.split(':');
    const idx = Number(parts[2]);
    const c = clipsFixture[idx];
    state.video = { video_id: c.video_id, url: 'https://youtu.be/' + c.video_id, clips: [] };
    state.ws = { getDuration: () => 9, setTime() {}, once() {} };
    state.region = null;
  },
};

vm.runInNewContext(src, ctx);

(async () => {
  // Open auto-collection toggle first so panel.hidden === false
  const toggleBtn = created.find(n => n.textContent === '자동 수집');
  toggleBtn.onclick();
  await fields.button.onclick();
  assert.equal(list.children.length, 3);

  const filterBar = created.find(n => n.className === 'emo-subbar' && n.innerHTML.includes('data-filter'));
  const statsPanel = created.find(n => n.className === 'emo-stats-panel');
  const detailPanel = created.find(n => n.className === 'emo-detail-panel');
  assert(filterBar && statsPanel && detailPanel);
  assert.equal(filterBar.hidden, false);

  // 1. Filter to 'unsaved' -> 2 clips (origIdx 1 and 2)
  filterBar.onclick({ target: { closest: sel => (sel === '[data-filter]' ? { getAttribute: () => 'unsaved' } : null) } });
  assert.equal(list.children.length, 2);
  assert.equal(list.children[0].dataset.origIndex, '1');
  await list.children[0].onclick();
  assert.deepEqual(reviewCalls, [1]);

  // 2. Detail panel renders probabilities, top-2 gap, gender scores, and disclaimer
  assert.match(detailPanel.innerHTML, /1·2위 점수 차: \+45\.0%p/);
  assert.match(detailPanel.innerHTML, /남성 92\.0%/);
  assert.match(detailPanel.innerHTML, /실제 정답률\(Accuracy\)이 아닙니다/);

  // 3. CLICK-PATH-003 regression: switching to manual prelabel + saving manual clip must NOT mark auto clip #1 saved!
  state.clipId = 'manualclip1_0001000_0004000';
  await ctx.prelabel('manualclip1_0001000_0004000');
  el.saveStatus.textContent = 'manualclip1_0001000_0004000 저장 완료';
  ctx.resetLabelPanel();
  assert.equal(list.children.length, 2, 'manual save must not mark auto clip saved');
  assert.match(filterBar.innerHTML, /검수 진행:<\/strong> 1 \/ 3 \(33\.3%\)/);

  // 4. CLICK-PATH-001 regression: re-open auto clip #1 under 'unsaved' filter and save -> immediately removed from 'unsaved' list!
  await list.children[0].onclick();
  assert.deepEqual(reviewCalls, [1, 1]);
  el.saveStatus.textContent = 'bbbbbbbbbbb_0002000_0005000 저장 완료';
  ctx.resetLabelPanel();
  await new Promise(r => setTimeout(r, 20));
  assert.equal(statsRefreshCount, 1);
  assert.equal(list.children.length, 1, 'saved clip must disappear from unsaved filter immediately');
  assert.equal(list.children[0].dataset.origIndex, '2');

  // 5. CLICK-PATH-002 regression: switch to 'all', navigate via 'next-unsaved' (uses real querySelector), then save -> button gets ✓
  filterBar.onclick({ target: { closest: sel => (sel === '[data-filter]' ? { getAttribute: () => 'all' } : null) } });
  filterBar.onclick({ target: { closest: sel => (sel === '[data-nav]' ? { getAttribute: () => 'next-unsaved' } : null) } });
  await new Promise(r => setTimeout(r, 20));
  assert.deepEqual(reviewCalls, [1, 1, 2]);
  assert.match(detailPanel.innerHTML, /분석 실패 — 확률 점수 없음/);
  assert.doesNotMatch(detailPanel.innerHTML, /width:0\.0%/);
  el.saveStatus.textContent = 'ccccccccccc_0003000_0006000 저장 완료';
  ctx.resetLabelPanel();
  assert.match(list.children[2].textContent, /^✓ /);

  // 6. Stats panel renders properly
  filterBar.onclick({ target: { closest: sel => (sel === '[data-role="toggle-stats"]' ? { textContent: '', setAttribute() {} } : null) } });
  assert.equal(statsPanel.hidden, false);
  assert.match(statsPanel.innerHTML, /검수자 확정 결과와의 일치율/);

  // 7. CLICK-PATH-004 regression: starting a new failing batch resets & hides stale filterBar and statsPanel!
  nextBatchId = 'job2';
  await fields.button.onclick();
  assert.equal(filterBar.hidden, true);
  assert.equal(statsPanel.hidden, true);

  console.log('PHASE 2-C + CLICK-PATH AUDIT REGRESSION TEST PASS');
})().catch(e => {
  console.error(e);
  process.exitCode = 1;
});
