import assert from 'node:assert/strict'
import { chromium } from 'playwright'
import { preview } from 'vite'

const server = await preview({ preview: { host: '127.0.0.1', port: 4173 } })
const url = server.resolvedUrls.local[0]
const browser = await chromium.launch({ channel: process.env.CHROME_CHANNEL || 'chrome' })
const errors = []
try {
  assert.equal(new URL(url).pathname, '/Swipenet/')
  for (const touch of [false, true]) {
    const page = await browser.newPage({
      reducedMotion: 'reduce', hasTouch: touch, isMobile: touch,
      viewport: touch ? { width: 390, height: 844 } : { width: 1440, height: 900 },
    })
    page.setDefaultTimeout(6000)
    page.on('pageerror', error => errors.push(error.message))
    page.on('response', r => { if (r.status() >= 400) errors.push(r.status() + ' ' + r.url()) })
    page.on('request', req => {
      if (req.url().startsWith('http') && !req.url().startsWith(url)) errors.push(req.url())
    })
    await page.goto(url)
    const text = page.locator('#text')
    const predictions = page.locator('#predictions button')
    const ready = () => page.locator('#predictions button:enabled').first().waitFor()
    await ready()
    await page.evaluate(() => document.fonts.ready)
    assert.equal(await text.inputValue(), '')
    assert.equal(await predictions.first().innerText(), 'music')
    assert.equal(await predictions.count(), 3)
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true)
    if (process.env.CAPTURE) {
      await page.waitForTimeout(250) // let key highlight transitions settle
      await page.screenshot({path: 'artifacts/web/' + (touch ? 'mobile' : 'desktop') + '.png'})
    }
    await page.locator('#about').click()
    assert(await page.locator('dialog').isVisible())
    await page.getByRole('button', { name: 'Close' }).click()
    for (const example of ['hello', 'world']) {
      await page.locator('.examples button').filter({ hasText: example }).click()
      await ready()
      assert.equal(await predictions.first().innerText(), example)
    }
    const cdp = touch && await page.context().newCDPSession(page)
    const press = async (type, x, y) => {
      if (touch) {
        await cdp.send('Input.dispatchTouchEvent', {
          type: 'touch' + type, touchPoints: type === 'End' ? [] : [{x, y}],
        })
      } else if (type === 'End') await page.mouse.up()
      else {
        await page.mouse.move(x, y)
        if (type === 'Start') await page.mouse.down()
      }
    }
    async function swipe(word) {
      const anchors = []
      for (const c of word) {
        const box = await page.locator('[data-letter="' + c + '"]').boundingBox()
        anchors.push([box.x + box.width/2, box.y + box.height/2])
      }
      await press('Start', ...anchors[0])
      for (let i = 1; i < anchors.length; i++) {
        const [x, y] = anchors[i - 1], [endX, endY] = anchors[i]
        for (let j = 1; j <= 12; j++) {
          const t = j / 12
          await press('Move', x + (endX-x)*t, y + (endY-y)*t)
        }
      }
      await press('End')
      await ready()
      return predictions.allInnerTexts()
    }
    const matches = await swipe('music')
    assert.equal(matches[0], 'music')
    assert.equal(await text.inputValue(), 'Music')
    await predictions.nth(1).click()
    assert.equal((await text.inputValue()).toLowerCase(), matches[1])
    await predictions.first().click()
    const second = await swipe('world')
    assert.equal(second[0], 'world')
    assert.equal(await text.inputValue(), 'Music world')
    await page.locator('[data-action="."]').click()
    assert.equal(await text.inputValue(), 'Music world.')
    await page.locator('#clear').click()
    assert.equal(await text.inputValue(), '')
    await page.locator('[data-action=undo]').click()
    assert.equal(await text.inputValue(), 'Music world.')
    await page.locator('[data-action=delete]').click()
    assert.equal(await text.inputValue(), 'Music world')
    await page.locator('#clear').click()
    for (const letter of 'hi') {
      const key = page.locator('[data-letter=' + letter + ']')
      if (touch) await key.tap()
      else await key.click()
    }
    assert.equal(await text.inputValue(), 'Hi')
    await page.locator('[data-action=enter]').click()
    await page.locator('.examples button').filter({hasText: 'hello'}).click()
    await ready()
    await predictions.first().click()
    assert.equal(await text.inputValue(), 'Hi\nHello')
    if (touch) {
      // Resizing must keep the path visible and all key hit areas in the viewport.
      for (const [width, height] of [[320, 568], [844, 390]]) {
        await page.setViewportSize({width, height})
        await page.waitForFunction(() => {
          const canvas = document.querySelector('canvas')
          return canvas.width === Math.round(canvas.clientWidth * devicePixelRatio)
        })
        assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
        const k = await page.locator('#keyboard').boundingBox()
        assert(k.x >= 0 && k.x + k.width <= width)
      }
    }
    console.log(touch ? 'Touch' : 'Mouse', 'passed', matches, second)
    await page.close()
  }
  assert.deepEqual(errors, [])
  console.log('Pages base path and local-only assets verified at', url)
} finally {
  await browser.close()
  server.httpServer.close()
}
