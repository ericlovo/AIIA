import assert from 'node:assert/strict'
import { mkdir } from 'node:fs/promises'
import { join } from 'node:path'
import { tmpdir } from 'node:os'
import { chromium } from 'playwright'
import { openStudioView } from './studio-navigation.mjs'

const output = process.env.SCREENSHOT_DIR || join(tmpdir(), 'aiia-studio-mobile')
await mkdir(output, { recursive: true })
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH })
const studioUrl = process.env.STUDIO_URL || 'http://127.0.0.1:5184/'
const at = '2026-10-27T12:00:00Z'
const agents = [
  { id: 'bot-1', name: 'Repo Warden', mission: 'Watch the local repository.', one_liner: 'Watch the local repository.', kind: 'coding', status: 'idle', skills: [], tools: ['Repository read'], repo_id: 'aiia', runs: [], loop_enabled: false, retired: false, last_run_at: at, last_result: 'No material changes.' },
]
const snapshot = {
  mode: 'public', schedule_enabled: true, kill_switch: false,
  status_banner: { state: 'waiting', label: 'Waiting for next run' },
  daily_summary: { day: '2026-10-27', timezone: 'America/Chicago', candidates_proposed: 2, inconclusive: 1, failed: 0, awaiting_human_review: 2 },
  bots: [{ id: 'bot-0', name: 'Healthcare research', segment: 'healthcare', tenant_id: 'synthetic-0', counts: { queued: 0, running: 0, completed: 50, failed: 0 }, budgets: { tokens: { used: 1, limit: 10 }, calls: { used: 1, limit: 10 }, seconds: { used: 1, limit: 10 } } }],
  budget: { tokens: { used: 1, limit: 10 }, calls: { used: 1, limit: 10 }, seconds: { used: 1, limit: 10 } },
  jobs: [], events: [], packets: [],
  job_counts: { queued: 0, leased: 0, running: 0, completed: 50, failed: 0, cancelled: 0 },
  health: { qwen: { status: 'available' }, jev: { status: 'available' }, managed_leads: { status: 'not_configured' } },
  model_activity: { qwen: { status: 'idle', active_jobs: [], calls: 0, completed: 0, replayed: 0, errors: 0 }, jev: { status: 'idle', active_jobs: [], calls: 0, completed: 0, replayed: 0, errors: 0 } },
  jev: { calls_per_minute: 0, verdict_mix: {}, latency_ms: null, errors: null },
}

async function open(page) {
  page.setDefaultTimeout(12000)
  await page.routeWebSocket('**/ws', ws => ws.onMessage(() => {}))
  await page.route('**/api/**', async route => {
    const path = new URL(route.request().url()).pathname
    const bodies = {
      '/api/agents': { agents },
      '/api/agents/resources': { repos: [], github: { status: 'disconnected' } },
      '/api/agents/models': { default: 'synthetic', models: [] },
      '/api/assignments': { assignments: [] },
      '/api/handoffs': { handoffs: [] },
      '/api/git-workspaces': { workspaces: [] },
      '/api/git-writes': { writes: [] },
      '/api/memory-inbox': { ideas: [], total: 0, offset: 0, counts: { unreviewed: 0, promoted: 0, dismissed: 0 } },
      '/api/studio/morning-note': { date: '2026-10-27', products: [], customers: [], decisions: [], needs_you_total: 0, failure: null },
      '/api/bd/snapshot': snapshot,
      '/api/health': { aiia: { status: 'online' }, ollama: { status: 'online' } },
      '/api/monitor': { services: { analyst: { id: 'analyst', name: 'App Analyst', status: 'not_configured', configured: false }, platform: { id: 'platform', name: 'AIIA Platform', status: 'not_configured', configured: false } } },
      '/api/voice/status': { status: 'not_configured', configured: false, reason: 'missing_key', tools: [] },
      '/api/tasks': [],
    }
    await route.fulfill({ json: bodies[path] ?? {} })
  })
  await page.addInitScript(() => {
    class Source {
      addEventListener() {}
      close() {}
    }
    window.EventSource = Source
  })
  await page.goto(studioUrl)
}

function noHorizontalScroll(page) {
  return page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1)
}

try {
  {
    const page = await browser.newPage({ viewport: { width: 390, height: 844 } })
    await open(page)
    const viewport = await page.locator('meta[name="viewport"]').getAttribute('content')
    assert.ok(viewport.includes('viewport-fit=cover'), viewport)
    assert.equal(await page.locator('meta[name="apple-mobile-web-app-capable"]').getAttribute('content'), 'yes')
    assert.equal(await page.locator('meta[name="theme-color"]').getAttribute('content'), '#10182a')
    assert.equal(await page.locator('link[rel="manifest"]').getAttribute('href'), '/manifest.webmanifest')
    assert.equal(await page.locator('link[rel="apple-touch-icon"]').getAttribute('href'), '/apple-touch-icon.png')
    const manifest = await page.evaluate(async () => {
      const response = await fetch('/manifest.webmanifest')
      return { ok: response.ok, type: response.headers.get('content-type'), body: await response.json() }
    })
    assert.equal(manifest.ok, true)
    assert.equal(manifest.body.display, 'standalone')
    assert.equal(manifest.body.name, 'AIIA Studio')
    const icon = await page.evaluate(async () => (await fetch('/apple-touch-icon.png')).ok)
    assert.equal(icon, true)
    await page.close()
  }

  for (const { width, height, label } of [
    { width: 390, height: 844, label: 'phone' },
    { width: 844, height: 390, label: 'landscape' },
    { width: 1024, height: 768, label: 'tablet' },
  ]) {
    const page = await browser.newPage({ viewport: { width, height } })
    await open(page)
    const nav = page.getByRole('navigation', { name: 'Studio', exact: true })
    await nav.getByRole('link', { name: 'Home', exact: true }).waitFor()
    const box = await nav.boundingBox()
    assert.ok(box, 'studio nav should be on screen')
    if (width <= 767) {
      assert.ok(box.y + box.height >= height - 8, `${label} nav should sit at the bottom (${box.y})`)
      for (const name of ['Home', 'Work', 'Research', 'Bots']) {
        const tab = await nav.getByRole('link', { name, exact: true }).boundingBox()
        assert.ok(tab.height >= 44, `${name} tab is ${tab.height}px`)
      }
      const more = await nav.locator('summary[aria-label="Studio tools"]').boundingBox()
      assert.ok(more.height >= 44, `More tab is ${more.height}px`)
    } else {
      assert.ok(box.y < 120, `${label} nav should stay under the header (${box.y})`)
    }

    await page.getByRole('heading', { level: 1, name: /Good (morning|afternoon|evening)\.$/ }).waitFor()
    assert.equal(await noHorizontalScroll(page), true, `${label} Home overflow`)
    await page.screenshot({ path: join(output, `home-${label}-${width}.png`), fullPage: false })

    await openStudioView(page, 'Work')
    await page.getByRole('heading', { name: 'Work', exact: true }).waitFor()
    assert.equal(await noHorizontalScroll(page), true, `${label} Work overflow`)
    await page.screenshot({ path: join(output, `work-${label}-${width}.png`), fullPage: false })

    await openStudioView(page, 'Research')
    await page.getByRole('heading', { name: 'Research', exact: true }).waitFor()
    assert.equal(await noHorizontalScroll(page), true, `${label} Research overflow`)
    await page.screenshot({ path: join(output, `research-${label}-${width}.png`), fullPage: false })

    await openStudioView(page, 'Bots')
    await page.getByRole('heading', { name: 'Bots', exact: true }).waitFor()
    const search = page.getByRole('searchbox', { name: 'Find a bot' })
    await search.waitFor()
    if (width <= 767) {
      const size = await search.evaluate(el => Number.parseFloat(getComputedStyle(el).fontSize))
      assert.ok(size >= 16, `bot search font-size is ${size}`)
    }
    assert.equal(await noHorizontalScroll(page), true, `${label} Bots overflow`)
    await page.screenshot({ path: join(output, `bots-${label}-${width}.png`), fullPage: false })

    await nav.locator('summary[aria-label="Studio tools"]').click()
    await nav.getByRole('link', { name: 'Memory', exact: true }).waitFor()
    assert.equal(await noHorizontalScroll(page), true, `${label} More overflow`)
    await page.screenshot({ path: join(output, `more-${label}-${width}.png`), fullPage: false })
    await nav.getByRole('link', { name: 'Memory', exact: true }).click()
    await page.getByRole('heading', { name: 'Memory log', exact: true }).waitFor()
    assert.equal(await noHorizontalScroll(page), true, `${label} Memory overflow`)
    await page.close()
  }
} finally {
  await browser.close()
}
console.log(`Screenshots: ${output}`)
