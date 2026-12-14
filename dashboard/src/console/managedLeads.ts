import { useSyncExternalStore } from 'react'

export const managedOrigin = 'https://managed-leads.vercel.app'
const studioOrigin = 'https://aiia.getsanction.com'
type Client = { id: string; name: string }
const fields = ['id', 'name', 'location', 'label', 'signal', 'date', 'source', 'step', 'contact', 'contactSource'] as const
export type Lead = Record<typeof fields[number], string>
type Connection = {
  phase: 'offline' | 'opening' | 'linked' | 'reading' | 'failed'
  clients: Client[]
  selected: string
  leads: Lead[]
  priorities: Lead[]
  message?: string
}
const empty: Connection = { phase: 'offline', clients: [], selected: '', leads: [], priorities: [] }
let view = empty
let popup: Window | null = null
let port: MessagePort | null = null
let timer = 0
let watch = 0
let refresh = 0
let request = 0
const listeners = new Set<() => void>()

function publish(next: Connection) {
  view = next
  for (const listener of listeners) listener()
}
function subscribe(listener: () => void) {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}
export function useManagedLeads() {
  return useSyncExternalStore(subscribe, () => view)
}

function validClients(rows: unknown): rows is Client[] {
  return Array.isArray(rows) && rows.every(row => typeof row?.id === 'string' && row.id &&
    typeof row.name === 'string' && row.name.trim()) && new Set(rows.map(row => row.id)).size === rows.length
}
function validLeads(rows: unknown, client: string): rows is Lead[] {
  return Array.isArray(rows) && rows.every(row => {
    if (!row || !fields.every(field => typeof row[field] === 'string')) return false
    try {
      const key = JSON.parse(row.id)
      return Array.isArray(key) && key.length === 3 && key[0] === client && key.every(value => typeof value === 'string') && key[2]
    } catch { return false }
  })
}

export function disconnectClients(message?: string) {
  clearTimeout(timer)
  clearInterval(watch)
  clearInterval(refresh)
  window.removeEventListener('focus', refreshVisible)
  window.removeEventListener('message', handshake)
  window.removeEventListener('pagehide', closeTab)
  document.removeEventListener('visibilitychange', resume)
  port?.postMessage({ type: 'disconnect' })
  port?.close()
  port = null
  popup = null
  request++
  publish({ ...empty, message })
}
function closeTab() { disconnectClients() }
export function refreshVisible() {
  if (!document.hidden && view.phase === 'linked' && listeners.size && !timer) readClient(view.selected, true)
}
function resume() {
  if (view.phase === 'opening') return
  if (document.hidden) {
    request++
    clearTimeout(timer)
    publish({ ...empty, selected: view.selected, phase: 'reading' })
  } else if (popup?.closed) disconnectClients()
  else readClient(view.selected)
}

function receive(event: MessageEvent) {
  if (event.target !== port) return
  const data = event.data
  if (data?.type === 'ended') return disconnectClients('Connection ended. Connect again to refresh your clients.')
  if (data?.request !== request) return
  clearTimeout(timer)
  timer = 0
  if (data.type === 'unavailable') {
    publish({ ...empty, selected: view.selected, phase: 'failed', message: 'Couldn’t refresh these leads.' })
    return
  }
  if (validClients(data.clients)) {
    const clients: Client[] = data.clients
    if (data.type === 'directory') {
      publish({ ...empty, clients, phase: 'linked', message: view.selected ? 'This workspace is no longer available.' : undefined })
      return
    }
    if (data.type === 'board' && data.client === view.selected && clients.some(row => row.id === data.client)
      && validLeads(data.leads, data.client) && validLeads(data.priorities, data.client)) {
      publish({ phase: 'linked', clients, selected: data.client, leads: data.leads, priorities: data.priorities })
      return
    }
  }
  disconnectClients('Couldn’t verify this workspace. Reconnect to Managed Leads.')
}

function handshake(event: MessageEvent) {
  if (event.origin !== managedOrigin || event.source !== popup || !popup || port || event.data?.type !== 'ml-ready-v1') return
  const channel = new MessageChannel()
  port = channel.port1
  port.onmessage = receive
  popup.postMessage({ type: 'studio-link-v1' }, managedOrigin, [channel.port2])
}

export function connectClients() {
  disconnectClients()
  if (location.origin !== studioOrigin || window.top !== window) {
    publish({ ...empty, message: 'Open the secure AIIA Studio site to connect your clients.' })
    return
  }
  popup = window.open(managedOrigin + '/?studio=research', '_blank', 'popup,width=460,height=600')
  if (!popup) {
    publish({ ...empty, message: 'Allow a new tab for this site, then connect again.' })
    return
  }
  request = 0
  publish({ ...empty, phase: 'opening' })
  window.addEventListener('message', handshake)
  window.addEventListener('pagehide', closeTab)
  document.addEventListener('visibilitychange', resume)
  window.addEventListener('focus', refreshVisible)
  refresh = window.setInterval(refreshVisible, 60000)
  watch = window.setInterval(() => {
    if (popup?.closed) disconnectClients('Managed Leads closed. Connect again to see clients.')
  }, 1500)
  timer = window.setTimeout(() => disconnectClients('Connection timed out. Try connecting again.'), 180000)
}

export function readClient(client: string, silent = false) {
  if (!port || popup?.closed) return disconnectClients('Reconnect to see your clients.')
  clearTimeout(timer)
  if (!silent) publish({ ...empty, clients: view.clients, selected: client, phase: 'reading' })
  port.postMessage({ type: 'read', client, request: ++request })
  timer = window.setTimeout(() => disconnectClients('Managed Leads stopped responding. Reconnect to see your clients.'), 25000)
}

export function showTopics() {
  if (!view.selected) return
  clearTimeout(timer)
  timer = 0
  request++
  publish({ ...empty, phase: 'linked', clients: view.clients })
}
