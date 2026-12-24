/* Optional local browser QA: node reproduction/test_scale_report.cjs RUN_FOLDER */
'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');
const root=path.resolve(process.argv[2]);
const src=path.join(root,'analysis');
const output=path.join(root,'preview');
const url=pathToFileURL(path.join(src,'Aircraft_Landing.html')).href;
fs.mkdirSync(output,{recursive:true});
const expected=fs.readFileSync(path.join(src,'all_subsets.csv'),'utf8').trim().split(/\r?\n/).slice(1).map(line=>{
  const [,members,,score,,valid]=line.split(',');
  return [members.split(' ').reduce((m,v)=>m+(1<<(Number(v.slice(1))-1)),0),+score,+valid];
});
assert.equal(expected.length,1023);
async function test(){
  const choice=[process.env.CHROME_PATH,'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'].find(p=>p&&fs.existsSync(p));
  const browser=await chromium.launch({executablePath:choice,headless:true,args:['--disable-background-networking','--disable-sync','--no-first-run']});
  try{
    const problems=[];
    for(const [w,h] of [[1320,960],[390,844],[320,720]]){
      const context=await browser.newContext({viewport:{width:w,height:h},offline:true,reducedMotion:'reduce',locale:'zh-CN'});
      const page=await context.newPage();
      page.setDefaultTimeout(5000);
      page.on('pageerror',err=>problems.push(String(err)));
      page.on('request',r=>{if(/^https?:/.test(r.url()))problems.push('External request')});
      await page.goto(url);
      await page.waitForSelector('#interactive:not([hidden])');
      await page.evaluate(()=>document.fonts.ready);
      assert.equal(await page.locator('#rows tr').count(),15);
      assert.equal(await page.textContent('#cpi'),'2,837.286');
      assert.equal(await page.textContent('#valid'),'15 / 15');
      assert.ok(await page.evaluate(()=>[...document.images].every(im=>im.complete&&im.naturalWidth>0)));
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
      if(w===1320){
        const bad=await page.evaluate(rows=>rows.filter(([mask,value,count])=>{
          const state=compute(mask,'42');
          return Math.abs(state.cpi-value)>1e-5||state.covered!==count;
        }),expected);
        assert.deepEqual(bad,[]);
      }
      if(w!==320)await page.screenshot({path:path.join(output,'cover_'+w+'.png')});
      await page.locator('#H02').focus();
      await page.keyboard.press('Space');
      assert.equal(await page.textContent('#delta'),'20.667');
      assert.equal(await page.textContent('#lost'),'1 / 15');
      await page.locator('[data-choice=dev1]').click();
      assert.equal(await page.textContent('#valid'),'14 / 15');
      assert.equal(await page.locator('input:checked').count(),1);
      assert.equal(await page.locator('#H09').isDisabled(),true);
      await page.locator('[data-choice=test1]').click();
      assert.equal(await page.textContent('#cpi'),'3,064.692');
      assert.equal(await page.textContent('#lost'),'7 / 15');
      await page.locator('[data-choice=dev5]').click();
      assert.equal(await page.textContent('#cpi'),'2,838.940');
      assert.equal(await page.locator('tr.changed').count(),1);
      if(w!==320){
        await page.locator('#interactive').evaluate(e=>e.scrollIntoView({block:'start'}));
        await page.screenshot({path:path.join(output,'selection_'+w+'.png')});
      }
      await page.locator('[data-choice=test4]').click();
      await page.locator('#seed').selectOption('43');
      assert.equal(await page.textContent('#cpi'),'2,816.286');
      await page.reload();
      assert.equal(await page.textContent('#cpi'),'2,816.286');
      assert.equal(await page.locator('input:checked').count(),4);
      await page.locator('#seed').selectOption('44');
      assert.equal(await page.textContent('#cpi'),'2,837.286');
      await page.goBack();
      assert.equal(await page.textContent('#cpi'),'2,816.286');
      await page.goto(url+'#s=x&m=0');
      await page.waitForFunction(()=>document.querySelectorAll('input:checked').length===10);
      assert.equal(await page.textContent('#cpi'),'2,837.286');
      await page.locator('details summary').first().click();
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
      await context.close();
    }
    const off=await browser.newContext({offline:true,javaScriptEnabled:false});
    const page=await off.newPage();
    await page.goto(url);
    assert.ok(await page.locator('noscript p').isVisible());
    assert.equal(await page.locator('details table').first().locator('tbody tr').count(),7);
    assert.equal(await page.locator('details table').last().locator('tbody tr').count(),15);
    await off.close();
    assert.deepEqual(problems,[]);
    console.log('Passed all 1023 saved subsets, presets, seeds, keyboard, history, offline images, no JS, 1320/390/320px widths.');
  }finally{await browser.close()}
}
test().catch(err=>{console.error(err);process.exitCode=1});
