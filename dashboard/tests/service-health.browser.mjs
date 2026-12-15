import assert from 'node:assert/strict'
import { mkdir } from 'node:fs/promises'
import { join } from 'node:path'
import { chromium } from 'playwright'

const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH })
try {
  for (const [width, height] of [[1440, 900], [900, 580], [390, 844], [320, 568]]) {
    const page = await browser.newPage({ viewport: { width, height }, hasTouch: true })
    let fallback = true
    await page.route('**/api/**', route => {
      const path = new URL(route.request().url()).pathname
      const services = Object.fromEntries([['default', 'App Analyst'], ['platform', 'AIIA Platform']].map(
        ([id, name]) => [id, { id, name, status: fallback ? 'not_configured' : 'offline', configured: !fallback }],
      ))
      const data = {
        '/api/monitor': { services },
        '/api/health': { aiia: { status: 'online' }, ollama: { status: 'online' } },
        '/api/agents/resources': { repos: [], github: { status: 'disconnected' } },
        '/api/agents/models': { models: [], default: '' },
        '/api/agents': { agents: [] },
        '/api/projects': { projects: [] },
      }[path] ?? {}
      return route.fulfill({ json: data })
    })
    await page.goto(process.env.STUDIO_URL + '#/projects')
    const header = page.locator('header.studio-toolbar')
    const status = header.locator('summary[aria-label="AIIA Studio service status"]')
    const tools = header.locator('summary[aria-label="Studio tools"]')
    await status.waitFor()
    assert.equal(await header.getByText('brain online', { exact: true }).isVisible(), false)
    assert.ok(await header.evaluate(el => el.scrollWidth <= el.clientWidth && el.clientHeight <= 48))
    const targets = await header.locator('summary, .studio-links a').evaluateAll(elements =>
      elements.map(element => [element.offsetWidth, element.offsetHeight]))
    assert.ok(targets.length === 6 && targets.every(([w, h]) => w >= 44 && h >= 44), JSON.stringify(targets))
    await status.tap()
    for (const label of ['brain online', 'ollama ready', 'App Analyst: Not configured', 'AIIA Platform: Not configured']) {
      await header.getByText(label, { exact: true }).waitFor()
    }
    assert.ok(await header.evaluate(el => el.scrollWidth <= innerWidth))
    if (process.env.SCREENSHOT_DIR) {
      await mkdir(process.env.SCREENSHOT_DIR, { recursive: true })
      await page.screenshot({ path: join(process.env.SCREENSHOT_DIR, width + '.png') })
    }
    await page.keyboard.press('Escape')
    assert.equal(await status.evaluate(el => document.activeElement === el), true)
    assert.equal(await header.getByText('brain online', { exact: true }).isVisible(), false)
    await status.tap()
    await tools.tap()
    assert.equal(await header.getByText('brain online', { exact: true }).isVisible(), false)
    await header.getByRole('link', { name: 'Map', exact: true }).waitFor()
    fallback = false
    await page.reload()
    await status.tap()
    await header.getByText('App Analyst: offline', { exact: true }).waitFor()
    await page.close()
  }
} finally {
  await browser.close()
}
