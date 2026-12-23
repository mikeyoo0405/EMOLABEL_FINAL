// Exercise the actual automatic module and original region/extraction functions.
const fs = require('node:fs'), vm = require('node:vm'), path = require('node:path');
const assert = require('node:assert/strict');
const read = name => fs.readFileSync(path.join(__dirname,'../integrated',name),'utf8');
const app = read('static/app.js');
const part = (a,b) => {
  const start = app.indexOf(a), end = app.indexOf(b,start);
  assert(start>=0 && end>start);
  return app.slice(start,end);
};
const fields = {select:{value:'urls'}, textarea:{value:'https://youtu.be/abcdefghijk'},
  input:{value:'10',parentElement:{},reportValidity:()=>true},button:{},span:{}};
let toggle, input, extracted, prelabels=0, loads=0, saved=false, reply;
const list = {items:[],replaceChildren(){this.items=[];this.btn=null},append(b){this.btn=b;this.items.push(b)}};
const state = {config:{},pendingOverwrite:true, genderLabel:{},emotionLabel:{}};
const badges=[];
const el = new Proxy({}, {get(obj,k){return obj[k] ||= {}}});
const context = {
  setTimeout,clearTimeout,state,el,confirm:()=>true,
  localStorage:{getItem(){},setItem(){}},
  resetLabelPanel(){state.clipId=null},getRadio(){return null},setRadio(){},updateSaveEnabled(){},
  document:{createElement:()=>({style:{},setAttribute(){},append(node){if (!node.appended) badges.push(node);node.appended=true},querySelector:k=>fields[k],lastElementChild:list}),
    querySelector:()=>({append(b){toggle=b},after(){}})},
  async api(url,opts){
    if(url==='/team/models') return {text:'missing', audio:'configured'};
    if(url.startsWith('/team/manual/'))return {combined:{label:'happy'}};
    if(url==='/automation'){input=JSON.parse(opts.body);return {batch:'job'}}
    if(url==='/automation/job')return reply || {status:'complete',clips:[{video_id:'abcdefghijk',start_ms:1250,end_ms:5000}]};
    assert.equal(url,'/api/videos/abcdefghijk/extract');
    extracted=JSON.parse(opts.body);
    return {clip_id:'fixture',duration_s:3.75};
  },
  async loadVideo(){
    loads++;
    assert.equal(el.urlInput.value,'emolabel-local:job:0');
    state.clipId=null;
    state.video={video_id:'abcdefghijk',url:'https://youtu.be/abcdefghijk',duration_s:9,
      clips:saved?[{start_s:1.25,end_s:5,annotated:true}]:[]};
    state.ws={getDuration:()=>9,setTime(t){this.time=t}};
    state.region=null;
    state.regions={addRegion(r){this.r=r},getRegions(){return [this.r]}};
  },
  setStatus(e,msg){e.textContent=msg},fmt:t=>t.toFixed(2),openLabelPanel(){},
  async prelabel(){prelabels++},REGION_COLOR:'blue',EXTRACT_TEXT:'extract'
};
vm.runInNewContext(part('function updateRegionReadout()', 'function nudge(')+
  part('async function extractClip()', 'async function prelabel(')+read('automation.js'),context);
(async()=>{
  toggle.onclick();
  await fields.button.onclick();
  assert.equal(input.kind,'urls');
  assert.equal(loads,0);
  await Promise.all([list.btn.onclick(),list.btn.onclick()]);
  assert.equal(loads,1);
  assert.equal(state.ws.time,1.25);
  assert.deepEqual(extracted,{start_s:1.25,end_s:5,overwrite:false});
  assert.equal(prelabels,1);
  saved=true;
  fields.select.value='channel';
  fields.textarea.value='@채널';
  await fields.button.onclick();
  assert.deepEqual(input,{kind:'channel',value:'@채널',count:10});
  await list.btn.onclick();
  assert.equal(loads,2);
  assert.equal(prelabels,1);
  assert.match(el.status.textContent,/이미 저장/);
  reply={status:'complete',target:10,downloaded:14,reused:2,failed:0,clips:Array.from({length:12},()=>({video_id:'abcdefghijk',start_ms:0,end_ms:3000}))};
  await fields.button.onclick();
  assert.match(fields.span.textContent,/목표 달성/);
  assert.equal(list.items.length,11);
  const more=list.btn;
  assert.match(more.textContent,/추가 클립 2개/);
  more.remove=()=>list.items.pop();
  more.onclick();
  assert.equal(list.items.length,12);
  reply.clips.length=3;
  await fields.button.onclick();
  assert.match(fields.span.textContent,/7개 부족/);
  assert.equal(list.items.length,3);
  assert.equal(loads,2);
  saved=false;
  let reviews=0;
  const radios={};
  Object.assign(context,{renderQC(){},updateSaveEnabled(){},setRadio(k,v){radios[k]=v}});
  Object.assign(state,{genderLabel:{female:'여성'},emotionLabel:{happy:'행복',sad:'슬픔'}});
  const api=context.api;
  context.api=async(url,opts)=>{
    if(url!=='/automation/job/review/0')return api(url,opts);
    assert.equal(opts.method,'POST');
    reviews++;
    return {clip_id:'team',gender:'female',emotion:'happy',transcript:'오늘',disagreement:true,
      models:{text:{label:'sad'},audio:{label:'happy'},combined:{label:'happy'}}};
  };
  reply.clips=[{video_id:'abcdefghijk',start_ms:1250,end_ms:5000,team_status:'review'}];
  Object.assign(reply.clips[0], {gender:'female',models:{text:{label:'sad'},audio:{label:'happy'},combined:{label:'happy'}}});
  await fields.button.onclick();
  assert.match(list.btn.textContent,/텍스트 슬픔 · 음성 행복 · 통합 행복/);
  await Promise.all([list.btn.onclick(),list.btn.onclick()]);
  assert.equal(reviews,1);
  assert.equal(state.clipId,'team');
  assert.equal(el.transcript.value,'오늘');
  assert.deepEqual(radios,{gender:'female',emotion:'happy'});
  assert.match(el.genderInfo.textContent,/불일치/);
  assert.deepEqual(badges.filter((_,i)=>i%2===0).map(x=>x.textContent),
    ['여성','슬픔','행복','행복 · 불일치, 검수 필요']);
  context.getRadio = ()=>'sad';
  el.saveStatus.textContent='team 저장 완료';
  context.resetLabelPanel();
  assert.match(badges[6].textContent,/행복 · 불일치, 검수 필요 · 저장 완료 슬픔/);
  assert.match(list.btn.textContent,/저장 완료 슬픔/);
  context.resetLabelPanel();
  assert.equal(badges[2].textContent,'설정 필요');
  assert.equal(badges[4].textContent,'설정됨');
  state.clipId='manual';
  context.getRadio = k => k==='emotion' ? 'sad' : 'female';
  radios.emotion='sad';
  await context.prelabel('manual');
  assert.equal(radios.emotion,'sad');
  assert.equal(badges[6].textContent,'행복');
  assert.equal(prelabels,2);
  context.resetLabelPanel();
  const outside={status:'abstained',label:null,reason:'unsupported_emotion'};
  reply.clips[0].models={text:{...outside,native:'두려움'},audio:{...outside,native:'두려움'},combined:outside};
  reply.clips[0].saved=true;
  reply.clips[0].confirmed='neutral';
  await fields.button.onclick();
  assert.match(list.btn.textContent,/원분류 1위 두려움.*보류 .*4종 외.*저장 완료 neutral/);
  // Missing transcript must preserve valid gender prediction and display Korean review reasons + single-modality reference.
  saved=false;
  const origApi = context.api;
  context.api = async(url,opts)=>{
    if(url!=='/automation/job/review/0')return origApi(url,opts);
    return {
      clip_id:'notext', gender:'female', emotion:null, transcript:'', disagreement:false,
      review_reasons:['asr_failed','no_transcript'],
      models:{
        text:{status:'failed',label:null},
        audio:{status:'ok',label:'happy'},
        combined:{status:'abstained',label:null,reason:'missing_valid_scores',reference:{modality:'audio',label:'happy'}}
      }
    };
  };
  reply.clips=[{
    video_id:'abcdefghijk',start_ms:1250,end_ms:5000,team_status:'review',
    gender:'female',review_reasons:['asr_failed','no_transcript'],
    models:{
      text:{status:'failed',label:null},
      audio:{status:'ok',label:'happy'},
      combined:{status:'abstained',label:null,reason:'missing_valid_scores',reference:{modality:'audio',label:'happy'}}
    }
  }];
  await fields.button.onclick();
  assert.match(list.btn.textContent,/AI 확인 필요 \(음성 인식 실패, 대사 없음\)/);
  assert.match(list.btn.textContent,/참고\(음성 단독\): 행복/);
  radios.gender = null; radios.emotion = 'sad';
  await list.btn.onclick();
  assert.equal(radios.gender,'female');
  assert.equal(radios.emotion,null);
  assert.match(el.genderInfo.textContent,/검수 사유: 음성 인식 실패, 대사 없음/);
  assert.match(badges[6].textContent,/보류 \(분석값 부족\) · 참고\(음성 단독\): 행복 · 검수 필요/);
  assert.equal(state.busy,false);
  console.log('Integrated UI handoff PASS');
})().catch(e=>{console.error(e);process.exitCode=1});
