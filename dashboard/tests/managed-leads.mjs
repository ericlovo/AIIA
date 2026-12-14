// After building both apps, run MANAGED_LEADS_DIST=.../dist node tests/managed-leads.mjs.
// Real browser origins, local bundles and synthetic HTTP responses only.
import assert from 'node:assert/strict'
import { mkdir } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { chromium, webkit } from 'playwright'

const studio = 'https://aiia.getsanction.com'
const managed = 'https://managed-leads.vercel.app'
const dist = process.env.MANAGED_LEADS_DIST
assert.ok(dist, 'Set MANAGED_LEADS_DIST to the built Managed Leads directory')
const output = process.env.SCREENSHOT_DIR || join(tmpdir(), 'aiia-client-review')
await mkdir(output, { recursive: true })
const budget = { tokens: { used: 5, limit: 40 }, calls: { used: 2, limit: 10 }, seconds: { used: 5, limit: 200 } }
const snapshot = {
  mode: 'live', status_banner: { state: 'waiting', label: 'Next run scheduled' },
  schedule_enabled: true, kill_switch: false, jobs: [], packets: [], events: [],
  bots: ['Healthcare', 'Commercial openings'].map((name, i) => ({ name, id: 'topic-' + i, counts: { queued: 0, running: 0, completed: 1, failed: 0 }, budgets: budget })),
  model_activity: {}, health: { qwen: { status: 'ready' }, jev: { status: 'ready' }, managed_leads: { status: 'ready' } }, jev: { verdict_mix: {} }, budget,
}
const tenants = ['Northstar Studio', 'Cedar Works', 'Summit Advisory', 'Bayview Health', 'Lake District', 'Field Research', 'Beacon Partners']
  .map((name, index) => ({ id: 'fixture-' + index, name }))
const first = tenants[0], second = tenants[1]
function board(tenant) {
  const account = { id: 'one', org: tenant === first ? 'Harbor Design Co.' : 'Valley Manufacturing', city: 'Minneapolis',
    streetAddress: '100 Example Avenue, Suite 305', state: 'MN', status: 'researching' }
  const review = { org: account.org, accountId: account.id, label: 'Expansion', sourceUrl: 'https://example.org/expansion',
    signal: 'The team announced a new office and plans to move in this spring.', signalDate: '2026-12-10',
    nextStep: 'Confirm the move date with the facilities team.',
    contact: { route: 'Facilities desk', sourceUrl: 'https://example.org/team' } }
  return { viewerId: 'demo-admin', tenant, profile: { todayReview: { items: [review] } }, accounts: [account],
    people: [], signals: [], deliveries: [{ id: 'batch', name: 'Staged research', revision: 1,
      summary: { submitted: 1, pending: 1, added: 0, eligible: 0, blocked: 1, correction: 0 }, history: [], status: 'review', brief: { version: '1' },
      candidates: [{ id: 'one', org: 'Grove Studio', decision: 'pending', contacts: [], checks: [], gaps: [], identityStatus: 'unknown', classification: 'cold', eligible: false,
      claims: [{ text: 'A second location is under construction.', sourceUrl: 'https://example.org/permit' }] }] }] }
}
const browser = process.env.WEBKIT ? await webkit.launch() : await chromium.launch({ executablePath: process.env.CHROMIUM_PATH })
try {
  const context = await browser.newContext({ viewport: { width: 900, height: 580 }, hasTouch: true, serviceWorkers: 'block' })
  context.setDefaultTimeout(5000)
  const errors = [], writes = [], boards = []
  let allowed = tenants, admin = true, wrong = false, expired = false, slow = false, failed = false
  context.on('page', p => p.on('pageerror', e => { console.log('browser fixture', e.message); errors.push(e.message) }))
  await context.addInitScript(() => { window.EventSource = class { addEventListener() {} close() {} } })
  await context.route('**/*', async route => {
    const req = route.request()
    const { origin, pathname, searchParams } = new URL(req.url())
    if (origin !== studio && origin !== managed) return route.abort()
    if (origin === managed && ['/api/login', '/api/logout'].includes(pathname)) return route.fulfill({ json: {} })
    if (req.method() !== 'GET') writes.push(pathname)
    const root = origin === studio ? 'dist' : dist
    if (pathname === '/') return route.fulfill({ path: join(root, 'index.html') })
    if (/^\/assets\/[\w.-]+$/.test(pathname)) return route.fulfill({ path: join(root, pathname) })
    if (origin === studio) {
      assert.ok(!req.url().includes('fixture-'))
      if (pathname === '/api/agents/resources') return route.fulfill({ json: { repos: [], github: { status: 'disconnected' } } })
      if (pathname === '/api/agents/models') return route.fulfill({ json: { models: [], default: '' } })
      if (pathname === '/api/integrations/typesafe/status') return route.fulfill({ json: { ready: false } })
      if (pathname === '/api/health') return route.fulfill({ json: { aiia: { status: 'online' }, ollama: { status: 'online' } } })
      if (pathname === '/api/agents') return route.fulfill({ json: { agents: [] } })
      if (pathname === '/api/monitor') return route.fulfill({ json: { services: {} } })
      if (pathname === '/api/bd/snapshot') return route.fulfill(expired ? { status: 401, json: {} } : { json: snapshot })
      return route.fulfill({ json: {} })
    }
    if (pathname === '/api/session') return route.fulfill({ json: { authenticated: true, user: { id: 'demo-admin', isAdmin: admin }, tenants: allowed } })
    const tenant = allowed.find(row => row.id === searchParams.get('tenant_id'))
    if (pathname === '/api/studio/board') {
      assert.ok(tenant && admin)
      boards.push(tenant.id)
      if (slow && tenant === first) await new Promise(resolve => setTimeout(resolve, 400))
      if (failed) return route.fulfill({ status: 503, json: {} })
      const payload = board(tenant)
      if (wrong) payload.tenant = second
      return route.fulfill({ json: payload })
    }
    if (pathname === '/api/workspace') return route.fulfill({ json: board(tenant) })
    if (pathname.startsWith('/api/deliveries')) return route.fulfill({ json: { deliveries: board(tenant).deliveries } })
    return route.fulfill({ json: {} })
  })
  const page = await context.newPage()
  const button = (p, name) => p.getByRole('button', { name, exact: true })
  const open = async () => {
    await button(page, 'Connect Managed Leads').waitFor()
    const popup = page.waitForEvent('popup')
    await button(page, 'Connect Managed Leads').tap()
    return popup
  }
  const connect = async () => {
    const popup = await open()
    await button(popup, 'Connect to AIIA').click()
    await page.bringToFront()
    await button(page, first.name).waitFor()
    return popup
  }
  const heading = page.locator('.lead-brief h3').first()
  const expectLead = async name => heading.filter({ hasText: name }).waitFor()
  const brief = page.locator('.lead-brief').first()
  await page.goto(studio + '/#/bd')
  admin = false
  const denied = await open()
  await button(denied, 'Use another account').waitFor()
  assert.equal(await button(denied, 'Connect to AIIA').count(), 0)
  await button(denied, 'Use another account').click()
  admin = true
  await denied.locator('input[autocomplete=username]').fill('fixture')
  await denied.locator('input[type=password]').fill('fixture')
  await button(denied, 'Sign in').click()
  await button(denied, 'Connect to AIIA').waitFor()
  await page.bringToFront()
  await button(page, 'Cancel').click()
  await denied.getByText('Connection closed').waitFor()
  await denied.close()
  const popup = await connect()
  assert.equal(boards.length, 0)
  await page.getByLabel('Find a client').fill('north')
  assert.equal(await button(page, second.name).count(), 0)
  await button(page, first.name).tap()
  await expectLead('Harbor Design')
  assert.deepEqual(boards, [first.id])
  assert.match(await brief.innerText(), /Facilities desk/)
  assert.equal(await brief.getByText('Read source').getAttribute('href'), 'https://example.org/expansion')
  assert.equal(await brief.getByText('Contact source').getAttribute('href'), 'https://example.org/team')
  for (const [width, height] of [[1350, 860], [390, 844], [1024, 650], [900, 580]]) {
    await page.setViewportSize({ width, height })
    assert.ok(await page.locator('.bd-page').evaluate(el => el.scrollWidth <= el.clientWidth + 1))
    if (width === 900) {
      const buttonRect = await brief.getByText('Open lead').boundingBox()
      assert.ok(buttonRect.height >= 44 && buttonRect.y + buttonRect.height <= height - 45)
    }
    await page.screenshot({ path: join(output, 'clients-' + width + '.png') })
    if (width === 390) {
      await page.locator('.picker-toggle').tap()
      await button(page, second.name).waitFor()
      await page.locator('.picker-toggle').tap()
    }
  }
  await button(page, 'Activity').tap()
  await button(page, 'Back to client').tap()
  await expectLead('Harbor Design')
  const linked = page.waitForEvent('popup')
  await brief.getByText('Open lead').click()
  const target = await linked
  await target.waitForURL(url => url.searchParams.get('workspace') === first.id && !url.hash)
  await target.locator('.account-brief-header h1').filter({ hasText: 'Harbor Design Co.' }).waitFor()
  await target.close()
  await page.bringToFront()
  const search = page.getByLabel('Search leads', { exact: true })
  await search.fill('Grove')
  await page.locator('.lead-preview').filter({ hasText: 'Grove' }).tap()
  await expectLead('Grove Studio')
  const staged = new URL(await brief.getByText('Open lead').getAttribute('href'))
  assert.deepEqual(JSON.parse(decodeURIComponent(staged.hash.slice(6))), [first.id, 'batch', 'one'])
  const batchPage = page.waitForEvent('popup')
  await brief.getByText('Open lead').click()
  const candidate = await batchPage
  await candidate.locator('.candidate-inspector').filter({ hasText: 'Grove Studio' }).waitFor()
  await candidate.close()
  await page.bringToFront()
  slow = true
  const loading = popup.waitForRequest('**/api/studio/board?tenant_id=' + first.id)
  await button(page, 'Refresh leads').tap()
  await loading
  await button(page, second.name).tap()
  await expectLead('Valley Manufacturing')
  await page.waitForTimeout(450)
  assert.doesNotMatch(await page.locator('.client-leads').innerText(), /Harbor Design/)
  slow = false
  allowed = [first]
  await page.evaluate(() => window.dispatchEvent(new Event('focus')))
  await page.getByText('This workspace is no longer available.').waitFor()
  assert.equal(await heading.count(), 0)
  allowed = tenants
  await button(page, first.name).tap()
  await expectLead('Harbor Design')
  failed = true
  await page.evaluate(() => window.dispatchEvent(new Event('focus')))
  await page.getByText('Couldn’t refresh these leads.').waitFor()
  assert.equal(await heading.count(), 0)
  failed = false
  wrong = true
  await button(page, 'Refresh leads').tap()
  await button(page, 'Connect Managed Leads').waitFor()
  assert.equal(await heading.count(), 0)
  await popup.close()
  wrong = false
  const linkedAgain = await connect()
  await button(page, first.name).tap()
  await expectLead('Harbor Design')
  await linkedAgain.close()
  await button(page, 'Connect Managed Leads').waitFor()
  assert.equal(await heading.count(), 0)
  const last = await connect()
  await button(page, first.name).tap()
  await expectLead('Harbor Design')
  expired = true
  await last.getByText('Connection closed').waitFor({ timeout: 20000 })
  assert.equal(await page.locator('.client-leads, .research-picker').count(), 0)
  assert.deepEqual(writes, [])
  assert.deepEqual(errors, [])
  console.log('PASS  Two-app consent, scoped boards, responsive layouts, source and record links, stale reads, revocation and session expiry. No writes.')
} finally {
  await browser.close()
}
