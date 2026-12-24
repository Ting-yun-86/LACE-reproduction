/* Offline browser, accessibility and data checks. Optional --pdf for the reading copy. */
'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
const target=pathToFileURL(path.join(__dirname,'LACE_research.html')).href;
const out=path.resolve(process.argv[2]||path.join(__dirname,'preview'));
const read=fs.readFileSync(path.join(__dirname,'evidence','observed_pairs.csv'),'utf8').trim().split(/\r?\n/);
const header=read.shift().split(',');
const rows=read.map(line=>{
 assert.ok(!line.includes('"')); // all columns are numbers or simple IDs
 const cells=line.split(',');
 assert.equal(cells.length,header.length);
 return Object.fromEntries(cells.map((x,i)=>[header[i],x]));
});
async function test(){
 fs.mkdirSync(out,{recursive:true});
 const executablePath=[process.env.CHROME_PATH,'C:/Program Files/Google/Chrome/Application/chrome.exe',
   'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'].find(x=>x&&fs.existsSync(x));
 const browser=await chromium.launch({headless:true,executablePath,args:['--disable-background-networking','--disable-sync','--no-first-run']});
 const errors=[];
 try{
  const settings={offline:true,locale:'zh-CN',reducedMotion:'reduce'};
  for(const [width,height] of [[1320,990],[390,844],[320,740]]){
   const ctx=await browser.newContext({...settings,viewport:{width,height}});
   const page=await ctx.newPage();
   page.setDefaultTimeout(12000);
   page.on('pageerror',e=>errors.push(String(e)));
   page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
   await page.goto(target,{waitUntil:'load'});
   await page.evaluate(()=>document.fonts.ready);
   assert.equal(await page.locator('#pair').inputValue(),'30');
   assert.equal(await page.locator('#request-list tbody tr').count(),rows.length);
   assert.equal(await page.locator('#pair option').count(),32);
   const overflow=async()=>await page.evaluate(()=>document.documentElement.scrollWidth-window.innerWidth);
   assert.equal(await overflow(),0);
   await page.screenshot({path:path.join(out,'start-'+width+'.png')});
   await page.locator('#inspect').screenshot({path:path.join(out,'pair-'+width+'.png')});
   const sizes=await page.evaluate(()=>[...document.querySelectorAll('header,main>section,main>article')].map(s=>[s.id,Math.round(s.getBoundingClientRect().height)]));
   console.log('viewport',width,sizes.flat().join(' '));
   // One pass per viewport through every state, including both endpoints.
   for(let x=0;x<rows.length;x++){
    const r=rows[x];
    await page.locator('#pair').selectOption(r.request);
    const state=await page.evaluate(()=>{
     const el=s=>document.querySelector(s);
     return {label:el('#pair-label').innerText,description:el('#explain').innerText,
      bars:[...document.querySelectorAll('.bar')].map(b=>[...b.children].map(q=>q.getBoundingClientRect().width/b.getBoundingClientRect().width*34)),
      table:[...document.querySelectorAll('#counts td')].map(c=>Number(c.textContent)),
      disabled:[el('#prev').disabled,el('#next').disabled],hash:location.hash,
      mainOverflow:document.documentElement.scrollWidth>innerWidth,
      plotOverflow:el('#inspect').scrollWidth>el('#inspect').clientWidth};
    });
    assert.equal(state.label,'#'+r.request+' · 第 '+r.iteration+' 轮 · '+r.operator+' · '+r.a+' / '+r.b);
    const expected=[+r.rank_wins_a,+r.rank_wins_b,0,0,+r.cost_wins_a,+r.cost_wins_b,+r.feasible_ties,+r.both_failed];
    assert.deepEqual(state.table,expected);
    state.bars.flat().forEach((a,k)=>assert.ok(Math.abs(a-expected[k])<.015));
    assert.equal(state.mainOverflow||state.plotOverflow,false);
    assert.equal(state.description.includes('反转'),r.lead_reversed==='1');
    assert.ok(state.description.includes('子代 '+r.child));
    assert.ok(state.description.includes(+r.child_beats_portfolio>0 ?
      '在 '+r.child_beats_portfolio+' 个' : '未能在任何开发实例上'));
    assert.deepEqual(state.disabled,[x===0,x===rows.length-1]);
    assert.equal(state.hash,'#pair-'+r.request);
   }
   await page.locator('#prev').focus();
   await page.keyboard.press('Enter');
   assert.equal(await page.locator('#pair').inputValue(),rows.at(-2).request);
   await page.locator('#next').focus();
   await page.keyboard.press('Space');
   assert.equal(await page.locator('#pair').inputValue(),rows.at(-1).request);
   await page.goto(target+'#pair-16');
   await page.waitForFunction(()=>document.querySelector('#pair').value==='16');
   await page.reload();
   assert.equal(await page.locator('#pair').inputValue(),'16');
   await page.goto(target+'#pair-999');
   await page.waitForFunction(()=>document.querySelector('#pair').value==='30');
   if(width===1320&&process.argv.includes('--pdf')){
    await page.goto(target);
    await page.reload();
    await page.emulateMedia({media:'print'});
    await page.pdf({path:path.join(__dirname,'LACE_research.pdf'),format:'A4',preferCSSPageSize:true,
      printBackground:true,displayHeaderFooter:false,tagged:true,outline:true});
   }
   await ctx.close();
  }
  const nojs=await browser.newContext({...settings,javaScriptEnabled:false,viewport:{width:390,height:844}});
  const page=await nojs.newPage();
  await page.goto(target);
  assert.equal(await page.locator('#controls').isVisible(),false);
  assert.equal(await page.locator('#request-list tbody tr').count(),32);
  assert.equal(await page.locator('#counts td').allTextContents().then(x=>x.join('|')),'18|16|0|0|0|16|14|4');
  await nojs.close();
  assert.deepEqual(errors,[]);
  console.log('PASS | 96 states | 3 widths | keyboard, fragments and offline fallback');
 }finally{await browser.close();}
}
test().catch(e=>{console.error(e);process.exitCode=1});
