/* Verify the offline report and export the static five-page version. */
'use strict';
const fs=require('node:fs');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const root=path.resolve(process.argv[2]);
const folder=path.join(root,'preview');
fs.mkdirSync(folder,{recursive:true});
const url=pathToFileURL(path.join(root,'Aircraft_Landing_MILP.html')).href;
const expected=fs.readFileSync(path.join(root,'tables','curves.csv'),'utf8').trim().split(/\r?\n/);
const head=expected.shift().split(',');
const lookup=expected.map(row=>row.split(',')).map(r=>({mode:r[0],seed:r[1],round:r[2],tag:r[3],cpi:+r[head.indexOf('test_cpi')]}));
async function main(){
 const exe=[process.env.CHROME_PATH,'C:/Program Files/Google/Chrome/Application/chrome.exe','C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'].find(s=>s&&fs.existsSync(s));
 const browser=await chromium.launch({headless:true,executablePath:exe,args:['--disable-background-networking','--disable-sync','--no-first-run']});
 try{
  const problems=[];
  for(const [width,height] of [[1320,940],[390,844],[320,750]]){
   const ctx=await browser.newContext({offline:true,viewport:{width,height},locale:'zh-CN',reducedMotion:'reduce'});
   const page=await ctx.newPage();
   page.setDefaultTimeout(15000);
   page.on('pageerror',e=>problems.push(String(e)));
   page.on('request',r=>{if(/^https?:/.test(r.url()))problems.push(r.url())});
   await page.goto(url);
   await page.waitForSelector('#app:not([hidden])');
   await page.evaluate(()=>document.fonts.ready);
   assert.equal(await page.textContent('#milp'),'2,837.286');
   assert.equal(await page.textContent('#other'),'3,163.731');
   assert.equal(await page.textContent('#wins'),'2 / 13 / 0');
   assert.equal(await page.locator('#cases tr').count(),15);
   assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
   if(width!==320)await page.screenshot({path:path.join(folder,'cover_'+width+'.png')});
   if(width===1320){
    const verified=await page.evaluate(rows=>{
      let tested=0;
      for(const r of rows){
        if(r.tag==='rank_milp')continue;
        el('mode').value=r.mode;el('seed').value=r.seed;el('rule').value=r.tag;el('round').value=r.round;draw(false);
        const other=+el('other').textContent.replace(/,/g,'');
        const all=[...el('cases').children];
        if(Math.abs(other-r.cpi)>.00051||all.length!==15)throw new Error(JSON.stringify(r));
        tested++;
      }return tested;
    },lookup);
    assert.equal(verified,210);
    await page.evaluate(()=>restore());
   }
   await page.locator('#mode').selectOption('matched');
   assert.equal(await page.textContent('#wins'),'0 / 15 / 0');
   await page.locator('#seed').selectOption('43');
   await page.locator('#rule').selectOption('greedy_rank');
   assert.equal(await page.textContent('#milp'),'2,816.286');
   await page.locator('#round').selectOption('0');
   assert.equal(await page.textContent('#milp'),'3,002.131');
   await page.reload();
   assert.equal(await page.inputValue('#round'),'0');
   await page.locator('#reset').click();
   assert.equal(await page.textContent('#wins'),'2 / 13 / 0');
   await page.locator('#seed').focus();
   await page.keyboard.press('ArrowDown');
   assert.equal(await page.textContent('#milp'),'2,816.286');
   await page.locator('#reset').click();
   await page.locator('#app').evaluate(o=>o.scrollIntoView({block:'start'}));
   await page.evaluate(async()=>{await Promise.all([...document.images].map(i=>i.decode()))});
   if(width!==320)await page.screenshot({path:path.join(folder,'explorer_'+width+'.png')});
   assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
   if(width===1320){
    await page.emulateMedia({media:'print'});
    const sizes=await page.evaluate(()=>{
      return [...document.querySelectorAll('section.sheet:not(.screenOnly)')].map(o=>{
        const foot=o.querySelector('footer');
        return [o.id,Math.round(foot.getBoundingClientRect().top-foot.previousElementSibling.getBoundingClientRect().bottom)];
      });
    });
    console.log('Print footer gap px',JSON.stringify(sizes));
    await page.pdf({path:path.join(root,'Aircraft_Landing_MILP.pdf'),format:'A4',preferCSSPageSize:true,printBackground:true,tagged:true});
   }
   await ctx.close();
  }
  const off=await browser.newContext({offline:true,javaScriptEnabled:false});
  const page=await off.newPage();
  await page.goto(url);
  assert.equal(await page.locator('#results tbody tr').count(),5);
  assert.ok(await page.locator('noscript p').isVisible());
  await off.close();
  assert.deepEqual(problems,[]);
  console.log('Checked 210 comparison states, three screen widths, offline loading, keyboard, static fallback and PDF export.');
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
