const { chromium } = require(process.env.PLAYWRIGHT_MODULE || 'playwright')
;(async () => {
  const browser = await chromium.launch({headless: true, ...(process.env.CHROME_PATH ? {executablePath: process.env.CHROME_PATH} : {})})
  try {
    const page = await browser.newPage({viewport: {width:1280, height:900}})
    const errors = []
    page.on('pageerror', error => errors.push(error.message))
    await page.goto('http://127.0.0.1:3088', {timeout:90000})
    await page.getByRole('button', {name:'View recipe', exact:true}).waitFor({timeout:60000})
    for (const title of ['Spaghetti carbonara', 'Potato Curry (Aloo Masala)']) {
      await page.setViewportSize(title.startsWith('Potato') ? {width:390,height:840} : {width:1280,height:900})
      await page.getByRole('button', {name:'Browse recipes',exact:true}).click()
      await page.getByRole('heading', {name:'Recipe collection · 663 recipes',exact:true}).waitFor()
      const heading = page.getByRole('heading', {name:title,exact:true})
      for (let i=0; i<30 && !await heading.count(); i++) await page.getByRole('button', {name:/Show more recipes/}).click()
      await page.getByRole('article').filter({has:heading}).getByRole('button').first().click()
      await page.getByRole('button', {name:/Choose this recipe/}).waitFor()
      if (await page.getByRole('dialog').count()) throw Error('Selection still opens a source-only popup')
      await page.getByRole('button', {name:/Choose this recipe/}).click()
      await page.getByLabel(/^Servings/).fill('2')
      await page.getByRole('button', {name:'Confirm',exact:true}).click()
      await page.getByRole('checkbox').first().waitFor()
      const review=page.getByRole('button', {name:'Review ingredient checklist',exact:true})
      await review.waitFor()
      const bounds=await review.boundingBox()
      if(!bounds || bounds.y<0 || bounds.y+bounds.height>page.viewportSize().height) throw Error('Preparation next action is outside the viewport')
      if(await page.getByLabel(/^Servings/).count()) throw Error('Blank serving input is still shown after confirmation')
      await review.click()
      await page.getByRole('button', {name:'I have all ingredients',exact:true}).click()
      await page.getByRole('button', {name:/Confirm checklist/}).click()
      await page.getByRole('button', {name:/Start cooking/}).click()
      await page.getByRole('heading', {name:'Ask CookMate',exact:true}).waitFor()
      await page.getByRole('textbox', {name:'Message CookMate',exact:true}).fill('How should I do this step?')
      await page.getByRole('button', {name:'Send',exact:true}).click()
      await page.getByRole('log').getByText('Follow the current instruction.',{exact:true}).waitFor()
      const timer = page.getByRole('button', {name:'Timer',exact:true})
      if (await timer.count()) await timer.click()
      else {
        await page.getByLabel('Timer (seconds)',{exact:true}).fill('60')
        await page.getByRole('button', {name:'Confirm',exact:true}).click()
      }
      await page.getByRole('button', {name:'Pause',exact:true}).click()
      await page.getByRole('heading', {name:'Cooking paused',exact:true}).waitFor()
      await page.reload()
      await page.getByRole('heading', {name:'Cooking paused',exact:true}).waitFor()
      await page.setViewportSize({width:390,height:840})
      await page.getByRole('heading', {name:'Ask CookMate',exact:true}).waitFor()
      await page.setViewportSize({width:1280,height:900})
      await page.getByRole('button', {name:'Resume cooking',exact:true}).click()
      for (let i=0; i<30; i++) {
        if (await page.getByRole('heading', {name:'You made it!',exact:true}).count()) break
        const response=page.waitForResponse(r=>r.url().endsWith('/events') && r.request().method()==='POST')
        await page.getByRole('button', {name:'Done',exact:true}).click()
        await response
        await page.getByRole('status').filter({hasText:'Working'}).waitFor({state:'hidden'})
      }
      await page.getByRole('heading', {name:'You made it!',exact:true}).waitFor()
      await page.getByRole('button', {name:'Rate 5 out of 5',exact:true}).click()
      await page.getByText('Your rating: 5/5',{exact:true}).waitFor()
      console.log('PASS dynamic source:',title,'selection, preparation, cooking chat, timer, refresh/resume, mobile, completion and feedback')
    }
    if(errors.length) throw Error(errors.join('\n'))
  } finally {await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1})
