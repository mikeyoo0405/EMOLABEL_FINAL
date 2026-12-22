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
const state = {config:{},pendingOverwrite:true};
const el = new Proxy({}, {get(obj,k){return obj[k] ||= {}}});
const context = {
  setTimeout,clearTimeout,state,el,confirm:()=>true,
  localStorage:{getItem(){},setItem(){}},
  document:{createElement:()=>({style:{},querySelector:k=>fields[k],lastElementChild:list}),
    querySelector:()=>({append(b){toggle=b},after(){}})},
  async api(url,opts){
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
  console.log('Integrated UI handoff PASS');
})().catch(e=>{console.error(e);process.exitCode=1});
