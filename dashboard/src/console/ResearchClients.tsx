import { useState } from 'react'
import { ArrowUpRight, Building2, ChevronDown, ChevronRight, CirclePlus, Compass, ExternalLink, Link2Off, RefreshCw, Search, X } from 'lucide-react'
import { laneLabel, laneOptionLabel, publicSource, type BDBot } from './bdModel'
import { connectClients, disconnectClients, managedOrigin, readClient, showTopics, useManagedLeads, type Lead } from './managedLeads'

export function ResearchPicker({ bots, topic, choose }: { bots: BDBot[]; topic: string; choose: (id: string) => void }) {
  const { clients, phase, selected, message } = useManagedLeads()
  const [filter, setFilter] = useState('')
  const [open, setOpen] = useState(false)
  const current = bots.find(bot => bot.id === topic)
  const active = selected ? 'Switch client' : (current ? laneLabel(current) : 'Clients & topics')
  const linked = phase !== 'offline' && phase !== 'opening'
  const matches = clients.filter(client => client.name.toLowerCase().includes(filter.toLowerCase().trim()))
  function closePicker() {
    setFilter('')
    setOpen(false)
    document.querySelector('.bd-page')?.scrollTo(0, 0)
  }
  return <div className="research-picker">
    <button className="picker-toggle" aria-expanded={open} onClick={() => setOpen(!open)}><Building2 size={18} /><span>{active}</span><ChevronDown size={17} /></button>
    <div className="research-options">
      <div className="research-caption">Clients
        {linked && <span>
          {!selected && <button aria-label="Refresh clients" title="Refresh clients" onClick={() => readClient('')}><RefreshCw size={16}/></button>}
          <button aria-label="Disconnect Managed Leads" title="Disconnect Managed Leads" onClick={() => { setFilter(''); disconnectClients() }}><Link2Off size={17}/></button>
        </span>}
      </div>
      {phase === 'opening' ? <div className="connection-hint" role="status">
        In the Managed Leads tab, choose Connect to AIIA.
        <button onClick={() => disconnectClients()}>Cancel</button>
      </div> : !linked ?
        <button className="connect-leads" onClick={connectClients}><CirclePlus size={18}/>Connect Managed Leads</button>
        : <>
          {clients.length > 6 && <label className="research-search"><Search size={17}/><input type="search" value={filter} placeholder="Find a client" aria-label="Find a client" onChange={e => setFilter(e.target.value)}/></label>}
          {matches.map(client => <button key={client.id} aria-pressed={selected === client.id}
            onClick={() => { closePicker(); readClient(client.id) }}>
            <Building2 size={17}/><span>{client.name}</span>
          </button>)}
          {!matches.length && phase !== 'failed' && <p className="connection-hint">{filter ? 'No matching clients.' : phase === 'reading' ? 'Refreshing…' : 'No clients assigned.'}</p>}
        </>}
      <div className="research-caption">Research topics</div>
      {[{ id: 'all', name: 'All topics' }, ...bots].map(bot =>
        <button key={bot.id} aria-pressed={!selected && topic === bot.id}
          onClick={() => { closePicker(); showTopics(); choose(bot.id) }}>
          <Compass size={17}/><span>{bot.id === 'all' ? bot.name : laneOptionLabel(bot)}</span>
        </button>)}
    </div>
    {message && !selected && <p className="connection-hint" role="status">{message}
      {location.origin !== 'https://aiia.getsanction.com' && <a href="https://aiia.getsanction.com/#/bd" rel="noreferrer">Open AIIA Studio</a>}
    </p>}
  </div>
}

function displayDate(value: string) {
  if (!/^\d{4}-\d{2}-\d{2}/.test(value)) return value
  const date = new Date(value.slice(0, 10) + 'T12:00:00')
  return Number.isNaN(date.getTime()) ? value : date.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' })
}

function LeadBrief({ lead, client }: { lead: Lead; client: string }) {
  const source = publicSource(lead.source)
  const contactSource = publicSource(lead.contactSource)
  const link = managedOrigin + '/?workspace=' + encodeURIComponent(client) + '#lead=' + encodeURIComponent(lead.id)
  return <article className="lead-brief">
    <div className="brief-meta"><span>{source ? lead.label || 'Research' : 'Verify source'}</span>
      {lead.date && <time>{displayDate(lead.date)}</time>}</div>
    <h3>{lead.name}</h3>
    {lead.location && <p className="lead-location">{lead.location}</p>}
    {lead.signal && <p className="lead-signal">{lead.signal}</p>}
    {source && <a href={source} target="_blank" rel="noopener noreferrer">Read source <ArrowUpRight size={16}/></a>}
    <div className="lead-next"><div><strong>Next step</strong><p>{lead.step || 'Review the lead in Managed Leads.'}</p></div>
      <a href={link} target="_blank" rel="noopener noreferrer">Open lead <ExternalLink size={16}/></a>
    </div>
    {lead.contact && contactSource && <div className="lead-contact"><strong>{lead.contact}</strong>
      <a href={contactSource} target="_blank" rel="noopener noreferrer">Contact source <ArrowUpRight size={16}/></a></div>}
    <small className="lead-qualification">Review qualifications in Managed Leads before acting.</small>
  </article>
}

export function ClientLeads() {
  const {clients, selected, leads, priorities, phase, message} = useManagedLeads()
  const [term, setTerm] = useState('')
  const [focused, setFocused] = useState('')
  const [limit, setLimit] = useState(20)
  const query = term.toLowerCase().trim()
  const name = clients.find(client => client.id === selected)?.name
  const matches = query ? leads.filter(lead => [lead.name, lead.location, lead.signal, lead.contact].some(text => text.toLowerCase().includes(query))) : leads
  const active = focused && matches.find(lead => lead.id === focused)
  const featured = active ? [active] : query ? [] : priorities
  const remaining = matches.filter(lead => !featured.some(item => item.id === lead.id))
  const status = phase === 'reading' ? 'Loading leads…' : message
  function focus(id: string) {
    setFocused(id)
    document.querySelector('.bd-page')?.scrollTo(0, 0)
    document.querySelector<HTMLElement>('.client-leads h2')?.focus({ preventScroll: true })
  }
  return <section className="client-leads" aria-label="Managed Leads">
    <h2 tabIndex={-1} className="sr-only">{name || 'Managed Leads'}</h2>
    <div className="research-title">
      <label className="research-search"><Search size={18}/>
        <input type="search" placeholder="Search leads" aria-label="Search leads" title="Search by name, location, contact or signal" value={term}
          onChange={event => { setTerm(event.target.value); setFocused(''); setLimit(20) }}/>
      </label>
      {phase === 'linked' && <span>{leads.length.toLocaleString()} open {leads.length === 1 ? 'lead' : 'leads'}</span>}
      <button aria-label="Refresh leads" disabled={phase === 'reading'} onClick={() => readClient(selected)}><RefreshCw size={17}/></button>
    </div>
    {status ? <p className="connection-hint" role="status">{status}</p> : <>
      {featured.length > 0 && <div className="research-caption">{active ? 'Selected lead' : 'Today’s priorities'}
        {active && <button aria-label="Close selected lead" onClick={() => focus('')}><X size={18}/></button>}</div>}
      {featured.map(lead => <LeadBrief key={lead.id} client={selected} lead={lead}/>)}
      {!matches.length && <p className="connection-hint">{query ? 'No matching leads.' : 'No open leads in this workspace.'}</p>}
      {remaining.length > 0 && <div className="research-caption">{query ? 'Search results' : featured.length ? 'More leads' : 'Open leads'}</div>}
      {remaining.slice(0,limit).map(lead =>
        <button key={lead.id} className="lead-preview" onClick={() => focus(lead.id)}>
          <span><strong>{lead.name}</strong>{lead.location && <small>{lead.location}</small>}<span>{lead.signal || lead.step}</span></span>
          <ChevronRight size={18}/>
        </button>)}
      {remaining.length > limit && <button className="leads-more" onClick={() => setLimit(limit + 20)}>Show more leads</button>}
    </>}
  </section>
}
