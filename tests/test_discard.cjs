const fs0=require('node:fs');
process.chdir(__dirname);
const template=fs0.readFileSync('test_automation_ui_unit.cjs','utf8').split('// 3. CLICK-PATH')[0];
eval(template.replace('vm.runInNewContext(src, ctx);','ctx.discardClip=()=>assert.fail("manual discard");vm.runInNewContext(src, ctx);')+`
  let fail=true,calls=0;
  const prev=ctx.api;
  el.discardBtn={};
  ctx.api=async(u,...args)=>{
    if(!u.includes('/discard/'))return prev(u,...args);
    calls++; if(fail)throw Error("failed");
    return {discarded:true,clip_id:state.clipId};
  };
  ctx.refreshClipList=()=>new Promise(r=>setTimeout(r,30));
  await ctx.discardClip();
  assert.equal(state.clipId,clipsFixture[1].clip_id);
  assert.equal(list.children.length,2);
  fail=false;
  await Promise.all([ctx.discardClip(),ctx.discardClip()]);
  assert.equal(calls,2);
  assert.equal(list.children.length,1);
  assert.deepEqual(reviewCalls,[1,2]);
  assert.equal(state.clipId,clipsFixture[2].clip_id);
  await ctx.discardClip();
  assert.equal(state.clipId,null);
  assert.deepEqual(reviewCalls,[1,2]);
  console.log('PASS discard, double click, failure, last clip');
})().catch(e=>{console.error(e);process.exitCode=1;})`);
