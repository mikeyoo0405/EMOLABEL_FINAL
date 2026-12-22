const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
function playheadPosition(time,duration,width){return Number.isFinite(time)&&Number.isFinite(duration)&&duration>0?Math.max(0,Math.min(1,time/duration))*width:0}
function setupPlayhead(){
  const media=$('#video'),wave=$('#wave-canvas'),parent=wave.parentElement;
  parent.style.position='relative';
  const cursor=document.createElement('div');
  cursor.id='wave-playhead';cursor.setAttribute('aria-hidden','true');
  Object.assign(cursor.style,{position:'absolute',width:'2px',background:'#20201d',boxShadow:'0 0 0 1px #fff',pointerEvents:'none',zIndex:'10'});
  parent.appendChild(cursor);
  let frame=null,down=null;
  function draw(){const r=wave.getBoundingClientRect(),p=parent.getBoundingClientRect();cursor.style.left=`${r.left-p.left+Math.min(Math.max(0,r.width-2),playheadPosition(media.currentTime,state.duration||media.duration,r.width))}px`;cursor.style.top=`${r.top-p.top}px`;cursor.style.height=`${r.height}px`;cursor.style.display=media.getAttribute('src')?'block':'none'}
  function tick(){draw();frame=media.paused||media.ended?null:requestAnimationFrame(tick)}
  media.addEventListener('play',()=>{if(frame===null)tick()});
  for(const event of ['pause','ended','emptied'])media.addEventListener(event,()=>{if(frame!==null)cancelAnimationFrame(frame);frame=null;draw()});
  for(const event of ['timeupdate','seeking','seeked','loadedmetadata'])media.addEventListener(event,draw);
  window.addEventListener('resize',draw);
  wave.addEventListener('pointerdown',e=>{down={x:e.clientX,y:e.clientY,region:state.region?{...state.region}:null}},true);
  wave.addEventListener('pointerup',e=>{if(down&&Math.hypot(e.clientX-down.x,e.clientY-down.y)<3&&Number.isFinite(media.duration)){const r=wave.getBoundingClientRect();state.region=down.region;media.currentTime=Math.max(0,Math.min(1,(e.clientX-r.left)/r.width))*media.duration;updateRegion();draw()}down=null});
  draw();
}
if(document.readyState==='complete')setupPlayhead();else window.addEventListener('load',setupPlayhead,{once:true});
const DEFAULT_NOTES='CONF=3; QUALITY=A; AMBIG=0; SECONDARY=; FLAGS=';
const state={items:[],final:[],worklists:[],currentBatch:null,active:null,page:1,pages:1,total:0,size:40,filter:'current',mode:'urls',reviewStarted:0,region:null,peaks:null,duration:0,videoId:null,peakAbort:null,drag:null,dirty:false};
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=n=>Number(n||0).toFixed(2);
async function api(path,options={}){const r=await fetch(path,{headers:{'Content-Type':'application/json'},...options});let j;try{j=await r.json()}catch{j={error:r.statusText}}if(!r.ok)throw new Error(j.error||j.detail||r.statusText);return j}
function status(node,text,cls=''){node.textContent=text;node.className=`status ${cls}`.trim()}
function toast(text){const e=$('#toast');e.textContent=text;e.style.display='block';clearTimeout(e.t);e.t=setTimeout(()=>e.style.display='none',3500)}
function settings(){return{whisper_model:'base',whisper_model_path:'models/whisper/base.pt',ollama_model:'qwen2.5:1.5b'}}

function setMode(mode){state.mode=mode;$$('.mode-tabs button').forEach(b=>b.classList.toggle('active',b.dataset.mode===mode));$('#urls-mode').classList.toggle('hidden',mode!=='urls');$('#channel-mode').classList.toggle('hidden',mode!=='channel')}
$('#open-collector').onclick=()=>$('#collector').classList.remove('hidden');$('#close-collector').onclick=()=>$('#collector').classList.add('hidden');$$('.mode-tabs button').forEach(b=>b.onclick=()=>setMode(b.dataset.mode));
$('#quick-url').onclick=()=>{const v=$('#quick-input').value.trim();$('#collector').classList.remove('hidden');if(v.startsWith('@')||v.includes('/channel/')||/youtube\.com\/@/.test(v)){setMode('channel');$('#channel-input').value=v}else{setMode('urls');$('#url-list').value=v}};$('#quick-input').onkeydown=e=>{if(e.key==='Enter')$('#quick-url').click()};
$('#start-collection').onclick=async()=>{try{const p=settings();if(state.mode==='urls'){p.urls=$('#url-list').value.split(/\n/).map(x=>x.trim()).filter(Boolean);if(!p.urls.length)throw new Error('URL을 입력하세요')}else{p.channel=$('#channel-input').value.trim();p.target_count=+$('#target-count').value;p.max_videos=+$('#max-videos').value;p.short_max_seconds=+$('#short-max').value;if(!p.channel)throw new Error('채널을 입력하세요');if(!Number.isInteger(p.target_count)||p.target_count<1||p.target_count>100)throw new Error('가져올 영상 개수는 1~100이어야 합니다')}status($('#global-status'),'영상 가져오는 중…','busy');const job=await api(`/api/jobs/${state.mode}`,{method:'POST',body:JSON.stringify(p)});state.currentBatch=job.batch_id;state.filter='current';state.page=1;localStorage.setItem('emolabel_current_batch',state.currentBatch);releasePlayer();await loadWorklists();await loadData();toast('수집과 분석을 시작했습니다');loadJobs()}catch(e){status($('#global-status'),e.message,'error')}};

async function loadData({preserve=true}={}){
  const request=state.listRequest=(state.listRequest||0)+1;
  const context=JSON.stringify([state.filter,state.currentBatch,state.page,state.size,state.qualitySort,state.emotionDisagreement]);
  const current=()=>request===state.listRequest&&context===JSON.stringify([state.filter,state.currentBatch,state.page,state.size,state.qualitySort,state.emotionDisagreement]);
  try{
    if(state.filter==='current'&&!state.currentBatch){state.items=[];state.total=0;state.pages=1;renderList();status($('#global-status'),'검수할 영상 없음');return}
    if(state.filter==='final'){
      const rows=await loadFinal();if(!current())return;
      state.final=rows;state.total=rows.length;state.pages=1;state.page=1;renderList();return;
    }
    const filter=state.filter==='current'?'pending':state.filter;
    const batch=state.filter==='current'&&state.currentBatch?`&batch_id=${encodeURIComponent(state.currentBatch)}`:'';
    const page=await api(`/api/candidates?page=${state.page}&size=${state.size}&filter=${filter}${batch}&sort=${encodeURIComponent(state.qualitySort||'original')}&disagreement=${state.emotionDisagreement?1:0}`);
    if(!current())return;
    if(state.page>Math.max(1,page.pages)){state.page=Math.max(1,page.pages);return loadData({preserve})}
    state.items=page.items;state.total=page.total;state.pages=Math.max(1,page.pages);renderList();
    if(!preserve&&state.active){const fresh=state.items.find(x=>x.candidate_id===state.active.candidate_id);if(fresh)state.active=fresh}
    const missing=state.items.filter(item=>item.quality_score==null).length;
    const hint=state.qualitySort&&['quality','face'].includes(state.qualitySort)&&missing?` · 이 페이지 ${missing}개 미분석 — 품질 정보 보충을 실행하세요`:'';
    status($('#global-status'),(state.total?`${state.total}개 · ${state.page}/${state.pages}쪽`:'검수할 영상 없음')+hint,'ok');
  }catch(e){if(current())status($('#global-status'),e.message,'error')}
}
async function loadFinal(){return api('/api/final')}
function visibleRows(){return state.filter==='final'?state.final:state.items}
function qualityBadge(c){
  const names={stable:'얼굴 안정',intermittent:'얼굴 간헐',none:'얼굴 미검출',failed:'얼굴 분석 실패',unavailable:'얼굴 미측정'};
  let q={};try{q=JSON.parse(c.quality_evidence_json||'{}')}catch{}
  const risk=q.review_risks?.status==='low_quality'?' · 품질 낮음':q.review_risks?.status==='review_needed'?' · 검수 필요':'';
  const detail=`규칙 기반 검수 우선순위 · 확률 아님 · 실제 화자 확인 아님 · 발화 ${q.speech_ms==null?'미측정':(q.speech_ms/1000).toFixed(1)+'초'} · 경계 절단 ${q.vad_boundary_cuts_speech===true?'의심':'미확정'} · 장면 전환 ${q.scene_transitions??'미측정'} · 중복 후보 ${q.duplicate_candidates?.length??'미측정'}`;
  return `<span class="tag" title="${esc(detail)}">${esc(names[c.face_status]||'품질 미분석')}${q.face?.multiple_frames?' · 다수 얼굴':''}${risk}${c.quality_score==null?'':` · ${Math.round(c.quality_score)}`}</span>`;
}
function renderList(){const rows=visibleRows();$('#clip-count').textContent=`전체 ${state.total}개`;$('#page-info').textContent=`${state.page} / ${state.pages}`;$('#prev-page').disabled=state.page<=1;$('#next-page').disabled=state.page>=state.pages;$('#clip-list').innerHTML=rows.map(c=>`<li data-id="${esc(c.candidate_id)}" class="${state.active?.candidate_id===c.candidate_id?'active':''}"><span class="range">${fmt(c.start_ms/1000)} – ${fmt(c.end_ms/1000)}</span><span class="clip-title">${esc(c.transcript||c.candidate_id)}</span>${qualityBadge(c)}<span class="tag ${esc(c.review_status)}">${c.metadata_required?'메타 검수':esc(c.review_status)}</span></li>`).join('')||'<li class="dim">이 쪽에 해당 작업이 없습니다</li>';$$('#clip-list li[data-id]').forEach(li=>li.onclick=()=>{const c=rows.find(x=>x.candidate_id===li.dataset.id);if(c)selectCandidate(c)})}
$('#prev-page').onclick=()=>{if(state.page>1){state.page--;loadData()}};$('#next-page').onclick=()=>{if(state.page<state.pages){state.page++;loadData()}};$$('.view-filters button').forEach(b=>b.onclick=async()=>{state.filter=b.dataset.filter;state.page=1;$$('.view-filters button').forEach(x=>x.classList.toggle('active',x===b));await loadData()});

async function loadWorklists(){state.worklists=await api('/api/worklists');if(!state.currentBatch)state.currentBatch=localStorage.getItem('emolabel_current_batch')||state.worklists[0]?.batch_id||null;if(!state.worklists.some(w=>w.batch_id===state.currentBatch)){state.currentBatch=state.worklists[0]?.batch_id||null;localStorage.setItem('emolabel_current_batch',state.currentBatch||'');releasePlayer()}const select=$('#worklist-select');select.innerHTML=state.worklists.map(w=>`<option value="${esc(w.batch_id)}">${esc(w.kind==='channel'?'채널':'URL')} · ${esc(w.display_name||w.source_reference||w.batch_id)} · 대기 ${w.pending_count}</option>`).join('')||'<option value="">작업 기록 없음</option>';select.value=state.currentBatch||'';select.onchange=async()=>{state.currentBatch=select.value||null;localStorage.setItem('emolabel_current_batch',state.currentBatch||'');state.filter='current';state.page=1;$$('.view-filters button').forEach(x=>x.classList.toggle('active',x.dataset.filter==='current'));releasePlayer();await loadData()}}
function releasePlayer(){state.mediaRequest=(state.mediaRequest||0)+1;if(state.peakAbort)state.peakAbort.abort();video.pause();video.removeAttribute('src');video.load();state.videoId=null;state.active=null;state.peaks=null;$('#label-panel').classList.add('disabled');$('#empty-video').style.display='block';video.style.display='none'}

async function selectCandidate(c){const videoChanged=state.videoId!==c.video_id;state.active=c;state.reviewStarted=Date.now();state.dirty=false;state.region={start:c.start_ms/1000,end:c.end_ms/1000};renderList();fillLabels(c);updateRegion();if(videoChanged)await loadSelectedVideo(c);else{$('#video').currentTime=state.region.start;paintWave()}}
function fillLabels(c){showEmotionComparison(c);$('#label-panel').classList.remove('disabled');$('#clip-id-label').textContent=c.candidate_id;$('#video-title').textContent=c.video_title||c.transcript||c.candidate_id;$('#video-info').textContent=`${c.channel_name||c.video_id} · ${fmt(c.video_duration_s)}s${c.width?` · ${c.width}×${c.height} @ ${fmt(c.frame_rate)}fps`:''}`;$('#transcript').value=c.transcript||'';$('#actor').value=c.actor||'';$('#notes').value=c.notes??DEFAULT_NOTES;$('#annotator-id').value=c.annotator_id||localStorage.getItem('emolabel_annotator_id')||'';$$('input[name=gender]').forEach(x=>x.checked=x.value===(c.gender||JSON.parse(c.gender_prediction_json||'{}').label||'unknown'));$$('input[name=emotion]').forEach(x=>x.checked=x.value===c.gold_emotion);$('#ai-emotion').textContent=c.predicted_emotion||(c.prediction_model?'미확정':c.text_emotion_attempt_status==='failed'?'분석 실패':'미분석');$('#ai-model').textContent=c.prediction_model||'';$('#metadata-warning').classList.toggle('hidden',!c.metadata_required);$('#pipeline-status').textContent=`자동 분석 결과 · ${c.prediction_model||'감정 모델 미실행'}`;$('#qc-line').classList.remove('hidden');$('#qc-line').innerHTML=`<span>${fmt((c.end_ms-c.start_ms)/1000)}초</span><span>${esc(c.video_codec||'codec 미확인')}</span><span>검수 ${esc(c.review_status)}</span>`;status($('#save-status'),'');updateSaveEnabled()}
async function loadSelectedVideo(c){const request=state.mediaRequest=(state.mediaRequest||0)+1;state.videoId=c.video_id;state.peaks=null;state.duration=c.video_duration_s||0;if(state.peakAbort)state.peakAbort.abort();state.peakAbort=new AbortController();const video=$('#video');video.pause();video.removeAttribute('src');video.load();$('#media-error').classList.add('hidden');$('#empty-video').style.display='none';video.style.display='block';status($('#extract-status'),'브라우저 호환 H.264 미리보기와 파형을 준비하는 중…','busy');video.src=`/media/preview/${encodeURIComponent(c.video_id)}`;try{const r=await fetch(`/api/videos/${encodeURIComponent(c.video_id)}/peaks`,{signal:state.peakAbort.signal});const p=await r.json();if(!r.ok)throw new Error(p.error||r.statusText);if(request!==state.mediaRequest||state.videoId!==c.video_id)return;state.peaks=p.peaks;state.duration=p.duration_s;paintWave();status($('#extract-status'),'준비 완료','ok')}catch(e){if(request===state.mediaRequest&&e.name!=='AbortError')showMediaError(`파형을 불러오지 못했습니다: ${e.message}`)}}
function showMediaError(message){const e=$('#media-error');e.textContent=message;e.classList.remove('hidden');status($('#extract-status'),message,'error')}
const video=$('#video');video.onerror=()=>showMediaError(`영상 재생 실패: ${video.error?.message||'코덱 변환 또는 파일 상태를 확인하세요'}`);video.onloadedmetadata=()=>{state.duration=video.duration||state.duration;if(state.region)video.currentTime=state.region.start;updateRegion()};video.onclick=()=>video.paused?video.play():video.pause();video.ontimeupdate=()=>{$('#time-readout').textContent=`${fmt(video.currentTime)} / ${fmt(video.duration||state.duration)}`;if(state.region&&video.currentTime>=state.region.end){if($('#loop-toggle').checked){video.currentTime=state.region.start;video.play()}else video.pause()}};

function paintWave(){const canvas=$('#wave-canvas'),ctx=canvas.getContext('2d'),r=canvas.getBoundingClientRect(),dpr=devicePixelRatio||1,w=Math.max(1,r.width),h=110;canvas.width=w*dpr;canvas.height=h*dpr;ctx.scale(dpr,dpr);ctx.fillStyle='#f5f4f0';ctx.fillRect(0,0,w,h);const peaks=state.peaks||[];ctx.strokeStyle='#9ba2a6';ctx.beginPath();for(let x=0;x<w;x++){const p=peaks[Math.min(peaks.length-1,Math.floor(x/w*peaks.length))]||0;ctx.moveTo(x,h/2-p*48);ctx.lineTo(x,h/2+p*48)}ctx.stroke();if(state.region&&state.duration){const a=state.region.start/state.duration*w,b=state.region.end/state.duration*w;ctx.fillStyle='rgba(36,84,125,.16)';ctx.fillRect(a,0,b-a,h);ctx.strokeStyle='#24547d';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(a,0);ctx.lineTo(a,h);ctx.moveTo(b,0);ctx.lineTo(b,h);ctx.stroke();ctx.fillStyle='#24547d';ctx.fillRect(a-5,0,10,15);ctx.fillRect(b-5,0,10,15)}}
function updateRegion(){if(!state.region)return;const d=state.duration||video.duration||Infinity;state.region.start=Math.max(0,Math.min(state.region.start,d-.05));state.region.end=Math.max(state.region.start+.05,Math.min(state.region.end,d));$('#region-start').textContent=fmt(state.region.start);$('#region-end').textContent=fmt(state.region.end);$('#region-dur').textContent=fmt(state.region.end-state.region.start);$('#extract-btn').disabled=false;paintWave()}
function setBounds(start,end){state.region={start,end};updateRegion()}
const canvas=$('#wave-canvas');canvas.onpointerdown=e=>{if(!state.duration)return;const r=canvas.getBoundingClientRect(),x=e.clientX-r.left,a=state.region.start/state.duration*r.width,b=state.region.end/state.duration*r.width;state.drag=Math.abs(x-a)<12?'start':Math.abs(x-b)<12?'end':x>=a&&x<=b?'region':'new';state.dragX=x;state.dragStart={...state.region};if(state.drag==='new'){const t=x/r.width*state.duration;state.region={start:t,end:Math.min(state.duration,t+.05)}}canvas.setPointerCapture(e.pointerId)};canvas.onpointermove=e=>{if(!state.drag)return;const r=canvas.getBoundingClientRect(),x=Math.max(0,Math.min(r.width,e.clientX-r.left)),t=x/r.width*state.duration;if(state.drag==='start')setBounds(Math.min(t,state.region.end-.05),state.region.end);else if(state.drag==='end'||state.drag==='new')setBounds(state.region.start,Math.max(t,state.region.start+.05));else{const delta=(x-state.dragX)/r.width*state.duration,d=state.dragStart.end-state.dragStart.start,s=Math.max(0,Math.min(state.duration-d,state.dragStart.start+delta));setBounds(s,s+d)}};canvas.onpointerup=()=>state.drag=null;
const frameDur=()=>1/(state.active?.frame_rate||30);$$('[data-nudge]').forEach(btn=>btn.onclick=()=>{if(!state.region)return;const [edge,v]=btn.dataset.nudge.split(':'),amount=v.endsWith('f')?(v.startsWith('-')?-frameDur():frameDur()):parseFloat(v);if(edge==='start')setBounds(state.region.start+amount,state.region.end);else setBounds(state.region.start,state.region.end+amount)});$('#set-start-btn').onclick=()=>setBounds(video.currentTime,state.region?.end??video.currentTime+.05);$('#set-end-btn').onclick=()=>setBounds(state.region.start,video.currentTime);$('#play-btn').onclick=()=>video.paused?video.play():video.pause();$('#play-region-btn').onclick=()=>{video.currentTime=state.region.start;video.play()};
document.addEventListener('keydown',e=>{if(['INPUT','TEXTAREA'].includes(document.activeElement?.tagName))return;if(e.code==='Space'){e.preventDefault();$('#play-btn').click()}else if(e.key.toLowerCase()==='l')$('#loop-toggle').checked=!$('#loop-toggle').checked;else if(e.key==='[')$('#set-start-btn').click();else if(e.key===']')$('#set-end-btn').click()});
async function extractSelection(){
  if(!state.active||!state.region||state.extracting)return;
  const candidate=state.active,batch=state.currentBatch,filter=state.filter;
  const bounds={start_s:state.region.start,end_s:state.region.end};
  state.extracting=true;
  try{
    status($('#extract-status'),'조정 구간 추출 중…','busy');
    const result=await api(`/api/candidates/${encodeURIComponent(candidate.candidate_id)}/adjust`,{method:'POST',body:JSON.stringify(bounds)});
    toast('기존 후보를 보존하고 새 구간을 저장했습니다');
    if(state.active!==candidate||state.currentBatch!==batch||state.filter!==filter)return;
    await loadData();
    if(state.active!==candidate||state.currentBatch!==batch||state.filter!==filter)return;
    const row=state.items.find(x=>x.candidate_id===result.candidate_id);
    if(row)selectCandidate(row);
  }catch(e){if(state.active===candidate&&state.currentBatch===batch)status($('#extract-status'),e.message,'error')}
  finally{state.extracting=false}
}
$('#extract-btn').onclick=extractSelection;

const getRadio=name=>$(`input[name=${name}]:checked`)?.value||null;function updateSaveEnabled(){state.dirty=true;$('#accept-btn').disabled=!state.active||!getRadio('emotion')||!$('#annotator-id').value.trim()}
$$('#label-panel input,#label-panel textarea').forEach(x=>x.addEventListener('input',updateSaveEnabled));
async function saveReview(reviewStatus){
  if(!state.active||state.saving)return;
  const candidate=state.active,batch=state.currentBatch,filter=state.filter;
  const emotion=reviewStatus==='accepted'?getRadio('emotion'):null;
  const annotator=$('#annotator-id').value.trim(),transcript=$('#transcript').value;
  if(reviewStatus==='accepted'&&(!emotion||!annotator))return;
  const metadata=reviewStatus==='accepted'?{valence:candidate.valence??4,arousal:candidate.arousal??4,gender:getRadio('gender')||'unknown',actor:$('#actor').value,notes:$('#notes').value,annotator_id:annotator}:null;
  state.saving=true;
  try{
    status($('#save-status'),'저장하는 중…','busy');
    await api(`/api/candidates/${encodeURIComponent(candidate.candidate_id)}/transcript`,{method:'POST',body:JSON.stringify({transcript})});
    localStorage.setItem('emolabel_annotator_id',annotator);
    const saved=await api(`/api/candidates/${encodeURIComponent(candidate.candidate_id)}/review`,{method:'POST',body:JSON.stringify({status:reviewStatus,emotion,reason:reviewStatus==='rejected'?'discarded_by_annotator':'',human_time_s:null,legacy_metadata:metadata})});
    if(saved.output&&saved.output.status!=='completed')throw new Error('검수는 저장되었으나 output 보완이 필요합니다: '+saved.output.error);
    toast(reviewStatus==='accepted'?'저장 완료':'검수 상태 저장 완료');
    if(state.active!==candidate||state.currentBatch!==batch||state.filter!==filter)return;
    await loadData();
    if(state.active!==candidate||state.currentBatch!==batch||state.filter!==filter)return;
    const next=state.items.find(x=>x.review_status==='pending'&&x.candidate_id!==candidate.candidate_id);
    if(next)selectCandidate(next);else releasePlayer();
  }catch(e){if(state.active===candidate&&state.currentBatch===batch)status($('#save-status'),e.message,'error')}
  finally{state.saving=false}
}
$('#accept-btn').onclick=()=>{if(state.active?.metadata_required&&!confirm('누락된 기존 라벨 필드를 직접 확인했습니까? 기존 승인 상태는 그대로 유지됩니다.'))return;saveReview('accepted')};$('#defer-btn').onclick=()=>saveReview('deferred');$('#reject-btn').onclick=()=>saveReview('rejected');

async function loadJobs(){
  if(loadJobs.inFlight)return;
  clearTimeout(loadJobs.timer);loadJobs.inFlight=true;
  let delay=10000;
  try{
    const jobs=(await api('/api/jobs?compact=1')).filter(j=>!['supplement','quality','audio_emotion'].includes(j.kind));
    const markup=jobs.slice(0,6).map(j=>`<span class="job-pill"><b>${esc(j.kind==='channel'?'채널':'URL')}</b> ${esc(j.phase||j.status)} · ${esc(collectionCountText(j))}${j.error?' · '+esc(j.error):''}</span>`).join('');
    if($('#job-strip').innerHTML!==markup)$('#job-strip').innerHTML=markup;
    const running=jobs.some(j=>['running','queued'].includes(j.status));
    if(loadJobs.wasRunning&&!running){await loadWorklists();await loadData()}
    loadJobs.wasRunning=running;delay=running?2000:10000;
  }catch(e){/* A failed status request must not interrupt annotation or playback. */}
  finally{loadJobs.inFlight=false;loadJobs.timer=setTimeout(loadJobs,delay)}
}
function collectionCountText(job){const c=job.counts||{},n=v=>v==null?'집계 전':v;return `요청 원본 ${n(c.requested)} · 다운로드 성공 ${n(c.downloaded)} · 분석 완료 원본 ${n(c.analyzed)} · 발화 후보 ${n(c.candidates)} · 중복 제외 원본 ${n(c.duplicates)} · 수집 실패 ${n(c.download_failed)} · 분석 실패 ${n(c.analysis_failed)} · 목표 미달 ${n(c.target_shortfall)} (실패 포함)`}
$('#stats-btn').onclick=async()=>{$('#stats-drawer').classList.remove('hidden');try{const [s,p]=await Promise.all([api('/api/stats'),api('/api/progress')]);$('#stats-content').innerHTML=`<p>유효 최종 클립 <b>${s.dataset.valid_count}</b> · 관측 영상 ${s.dataset.yield_observed_video_count}개</p>`;$('#progress-body').innerHTML=p.map(r=>`<tr><td>${esc(r.title||r.youtube_video_id)}</td><td>${esc(r.download_status||r.file_status)}</td><td>${esc(r.processing_status||'대기')}</td><td>${r.candidate_count??'—'}</td><td>${r.elapsed_s==null?'—':fmt(r.elapsed_s)+'s'}</td></tr>`).join('')}catch(e){toast(e.message)}};$('#close-stats').onclick=()=>$('#stats-drawer').classList.add('hidden');
async function init(){const config=await api('/api/config');$('#api-status').textContent=!config.youtube_api_configured?'채널 수집을 사용할 수 없습니다':'';await loadWorklists();await loadData();loadJobs();window.addEventListener('resize',paintWave)}init().catch(e=>status($('#global-status'),e.message,'error'));
const supplementButton=document.createElement('button');supplementButton.textContent='누락 분석 보충';$('#worklist-select').after(supplementButton);
supplementButton.onclick=async()=>{try{if(!state.currentBatch)throw new Error('수집 작업을 선택하세요');supplementButton.disabled=true;const job=await api('/api/supplement',{method:'POST',body:JSON.stringify({batch_id:state.currentBatch})});async function poll(){try{const current=(await api('/api/jobs?compact=1')).find(x=>x.job_id===job.job_id);if(!current)throw new Error('작업 상태를 확인할 수 없습니다');const last=current.last_result;status($('#global-status'),last?`분석 보충: ${last.stage} · ${last.status}`:'분석 보충 중…');if(['queued','running'].includes(current.status)){setTimeout(poll,2000);return}supplementButton.disabled=false;toast(current.status==='completed'?'누락 분석 보충 완료':current.error);await loadData();}catch(e){supplementButton.disabled=false;toast(e.message)}}poll();}catch(e){supplementButton.disabled=false;toast(e.message)}};
const manageButton=document.createElement('button');manageButton.textContent='작업 관리';$('#worklist-select').after(manageButton);
const manageDialog=document.createElement('dialog');document.body.appendChild(manageDialog);
async function renderManagement(){const jobs=await api('/api/worklists?all=1');manageDialog.innerHTML='<h2>작업 관리</h2><p>숨기기는 실행 중인 작업을 중단하지 않습니다.</p>'+jobs.map(j=>`<div data-batch="${esc(j.batch_id)}"><input aria-label="작업 이름" value="${esc(j.display_name||j.batch_id)}"><span>${esc(j.status)}</span><button data-action="rename">이름 변경</button><button data-action="${j.hidden?'restore':'hide'}">${j.hidden?'복원':'숨기기'}</button>${!j.total_candidates&&!['running','queued'].includes(j.status)?'<button data-action="hide_empty">빈 작업 정리</button>':''}</div>`).join('')+'<button id="close-work-management">닫기</button>';manageDialog.querySelector('#close-work-management').onclick=()=>manageDialog.close();manageDialog.querySelectorAll('[data-action]').forEach(button=>button.onclick=async()=>{try{const row=button.closest('[data-batch]');await api('/api/worklists/manage',{method:'POST',body:JSON.stringify({batch_id:row.dataset.batch,action:button.dataset.action,name:row.querySelector('input').value})});await loadWorklists();await loadData();await renderManagement()}catch(e){toast(e.message)}})}
manageButton.onclick=async()=>{try{await renderManagement();manageDialog.showModal()}catch(e){toast(e.message)}};
const resumeButton=document.createElement('button');resumeButton.textContent='작업 재개';$('#worklist-select').after(resumeButton);
resumeButton.onclick=async()=>{try{if(!state.currentBatch)throw new Error('작업을 선택하세요');await api('/api/jobs/resume',{method:'POST',body:JSON.stringify({batch_id:state.currentBatch})});toast('기존 파일을 재사용하여 작업을 재개합니다');loadJobs()}catch(e){toast(e.message)}};



const qualitySort=document.createElement('select');
qualitySort.setAttribute('aria-label','후보 정렬');
qualitySort.innerHTML='<option value="original">원래 순서</option><option value="quality">검수 우선순위</option><option value="face">얼굴 검출 우선</option><option value="emotion">감정 검수 우선</option>';
$('#worklist-select').after(qualitySort);
qualitySort.onchange=()=>{state.qualitySort=qualitySort.value;state.page=1;loadData()};
const previewChannel=document.createElement('button'),previewResult=document.createElement('p');
previewChannel.textContent='수집 가능 영상 확인';previewChannel.type='button';
$('#channel-input').after(previewChannel,previewResult);
previewChannel.onclick=async()=>{
  previewChannel.disabled=true;const channel=$('#channel-input').value.trim();
  previewResult.textContent='조회 중…';
  try{
    const r=await api('/api/channel-preview',{method:'POST',body:JSON.stringify({channel,target_count:+$('#target-count').value})});
    if(channel!==$('#channel-input').value.trim()){previewResult.textContent='채널이 변경되었습니다. 다시 확인하세요';return}
    previewResult.textContent=`조회 ${r.examined}개 (상한 ${r.search_limit}) · Shorts 후보 ${r.shorts_candidates}개 · 기존 파일 ${r.downloaded_verified}개 · 신규 후보 ${r.new_candidates}개 · 요청 ${r.requested}개 · 파일 확인 필요 ${r.local_file_needs_attention}개. ${r.note}`;
  }catch(e){previewResult.textContent=e.message}
  finally{previewChannel.disabled=false}
};
const qualitySupplement=document.createElement('button');
qualitySupplement.type='button';qualitySupplement.textContent='품질 정보 보충';
qualitySort.after(qualitySupplement);
qualitySupplement.onclick=async()=>{
  if(!state.currentBatch){toast('수집 작업을 선택하세요');return}
  qualitySupplement.disabled=true;
  try{
    const batch=state.currentBatch;
    const job=await api('/api/quality-supplement',{method:'POST',body:JSON.stringify({batch_id:batch})});
    async function pollQuality(){
      try{
        const current=(await api('/api/jobs?compact=1')).find(j=>j.job_id===job.job_id);
        if(!current)throw new Error('품질 작업 상태를 확인할 수 없습니다');
        qualitySupplement.textContent=`품질 보충 ${current.processed_videos||0}개 원본`;
        if(['queued','running'].includes(current.status)){setTimeout(pollQuality,2000);return}
        qualitySupplement.disabled=false;qualitySupplement.textContent='품질 정보 보충';
        if(current.status==='failed')throw new Error(current.error||'품질 분석 실패');
        if(state.currentBatch===batch)await loadData();
        toast('품질 정보 보충 완료. 얼굴 모델이 없거나 분석이 실패한 항목은 표시를 확인하세요');
      }catch(e){qualitySupplement.disabled=false;qualitySupplement.textContent='품질 정보 보충';toast(e.message)}
    }
    pollQuality();
  }catch(e){qualitySupplement.disabled=false;toast(e.message)}
};

// Supplementary information only: these functions never set human form values.
function emotionSummary(c){
  const audio=c.audio_emotion_status==='failed'?'분석 실패':c.audio_emotion|| (c.audio_emotion_status?'미확정':'미분석');
  const agreement={agree:'일치',disagree:'불일치 · 검수 필요',text_only:'음성 결과 없음',audio_only:'텍스트 결과 없음',unanalysed:'미분석'};
  return `음성 AI: ${audio} · AI 추천: ${c.emotion_recommendation||'미확정'} · ${agreement[c.emotion_agreement]||'미분석'}`;
}
function showEmotionComparison(c){
  let target=$('#audio-emotion-summary');
  if(!target){target=document.createElement('div');target.id='audio-emotion-summary';target.className='ai-assist';$('#ai-emotion').parentElement.after(target)}
  target.textContent=emotionSummary(c);
}
const emotionFilter=document.createElement('button');emotionFilter.textContent='AI 불일치만';emotionFilter.setAttribute('aria-pressed','false');qualitySort.after(emotionFilter);
emotionFilter.onclick=()=>{state.emotionDisagreement=!state.emotionDisagreement;emotionFilter.setAttribute('aria-pressed',String(state.emotionDisagreement));state.page=1;loadData()};
function addAudioEmotionButton(retry){
  const button=document.createElement('button');button.textContent=retry?'음성 AI 실패 재시도':'음성 AI 보충';emotionFilter.after(button);
  button.onclick=async()=>{
    try{
      if(!state.currentBatch)throw new Error('수집 작업을 선택하세요');
      button.disabled=true;
      const job=await api('/api/audio-emotion',{method:'POST',body:JSON.stringify({batch_id:state.currentBatch,retry_failed:retry})});
      async function poll(){
        try{
          const current=(await api('/api/jobs?compact=1')).find(x=>x.job_id===job.job_id);
          if(!current)throw new Error('서버 재시작 후 음성 AI 보충을 다시 누르세요. 완료된 결과는 재사용됩니다.');
          const last=current.last_result;
          status($('#global-status'),last?`음성 AI: ${last.candidate_id} · ${last.status}${last.error_type?' · '+last.error_type:''}`:'음성 AI 대기 중');
          if(['queued','running'].includes(current.status)){setTimeout(poll,2000);return}
          button.disabled=false;
          if(current.status==='failed')throw new Error(current.error||'음성 분석 실패');
          await loadData();
          const fresh=state.items.find(c=>c.candidate_id===state.active?.candidate_id);
          if(fresh)showEmotionComparison(fresh); // No player reset or unsaved label changes.
        }catch(e){button.disabled=false;toast(e.message)}
      }
      poll();
    }catch(e){button.disabled=false;toast(e.message)}
  };
}
addAudioEmotionButton(false);addAudioEmotionButton(true);
