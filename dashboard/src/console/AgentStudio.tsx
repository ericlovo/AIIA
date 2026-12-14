import { useEffect, useMemo, useRef, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api, type Agent, type AgentDefinition, type AgentKind, type OutputChannel } from '../lib/api'
import { ONE_LINER_MAX, OUTPUT_CHANNELS } from './agentConfig'
import { ChannelChip } from './ChannelChip'
import { ChevronLeft, Plus, Search } from 'lucide-react'
import { gitStanceLabel, groupAgentsByKind, pausedReviewLabel, productRepoLabel, resolveUseWhen } from './agentRoster'
import { filterAgents, hasSlackGap, noReviewedOutput, sortAgents, valueGlance, type ValueSort } from './agentValue'
import { AgentWorldCanvas } from './AgentWorldCanvas'
import { StudioNav } from './StudioNav'
import { VIEWS, type StudioView } from './studioRoute'
import { PageHeader } from './PageHeader'
import { navigate, replaceRoute, useStudioRoute } from './useStudioRoute'
import { ClientMeetings } from './ClientMeetings'
import { WorkBoard } from './WorkBoard'
import { ActivityOverview } from './ActivityOverview'
import { Switchboard } from './Switchboard'
import { Today } from './Today'
import { MorningNote } from './MorningNote'
import { Jobs } from './Jobs'
import { BDConductor } from './BDConductor'
import { Desk } from './Desk'
import { BDRecord } from './BDRecord'
import { Bots } from './Bots'
import { Projects } from './Projects'
import { MemoryLog } from './MemoryLog'
import { SignalJobs } from './SignalJobs'
import { AgentTimeline } from './AgentTimeline'
import { PanelBoundary } from './ErrorBoundary'
import type { ReviewBucket } from '../lib/api'

type Draft = AgentDefinition

const EMPTY_DRAFT: Draft = {
  name: '',
  mission: '',
  persona: 'Focused, pragmatic, and direct.',
  skills: [],
  tools: ['Local memory'],
  repo_id: '',
  temperature: 0.35,
  max_tokens: 1200,
  loop_enabled: false,
  loop_interval_minutes: 60,
  loop_task: '',
  loop_max_runs_per_day: 4,
  one_liner: '',
  output_channel: 'studio_inbox',
  kind: '',
  use_when: '',
  retired: false,
  handles: [],
}

const EMPTY_AGENTS: Agent[] = []

// Each view gets its own boundary, so one bad record cannot take the navigation with it.
const VIEW_NAMES = { ...Object.fromEntries(VIEWS.map(item => [item.id, item.label])), home: 'Morning note' } as Record<StudioView, string>

const SKILL_LIBRARY = ['Research', 'Planning', 'Writing', 'Analysis', 'Coding', 'Memory']
const TOOL_LIBRARY = ['Local memory', 'Repository read', 'GitHub read', 'Git workspace']

export function AgentStudio() {
  const qc = useQueryClient()
  const { data, isLoading, isError } = useQuery({ queryKey: ['agents'], queryFn: api.agents, refetchInterval: 10_000 })
  const { data: resources } = useQuery({ queryKey: ['agent-resources'], queryFn: api.agentResources })
  const { data: health } = useQuery({ queryKey: ['health'], queryFn: api.health, refetchInterval: 15_000 })
  const { data: models } = useQuery({ queryKey: ['agent-models'], queryFn: api.agentModels, staleTime: 60_000, retry: false })
  const miniState = !health ? 'checking' : health.ollama?.status === 'online' ? 'online' : 'offline'
  const agents = data?.agents ?? EMPTY_AGENTS
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const { route, key } = useStudioRoute()
  const view = route.view
  const [creating, setCreating] = useState(false)
  const inspector = useRef<HTMLElement>(null)
  const directory = useRef<HTMLElement>(null)
  useEffect(() => {
    if (view === 'agents' && (selectedId || creating)) {
      inspector.current?.scrollTo(0, 0)
      inspector.current?.focus({ preventScroll: true })
      if (window.matchMedia('(max-width: 767px)').matches) inspector.current?.scrollIntoView({ block: 'start' })
    }
  }, [view, selectedId, creating])
  const [inspectorView, setInspectorView] = useState<'activity' | 'configuration'>('activity')
  const [draft, setDraft] = useState<Draft>(EMPTY_DRAFT)
  const [agentQuery, setAgentQuery] = useState('')
  const [onlyQuiet, setOnlyQuiet] = useState(false)
  const [showRetired, setShowRetired] = useState(false)
  const [agentSort, setAgentSort] = useState<ValueSort>('reviewed')
  const routeAgentId = route.view === 'agents' ? route.agentId : undefined
  // Arriving at #/agents/:id selects that agent once, as soon as it has loaded.
  // Adjusting state during render (not in an effect) avoids a flash of the old selection.
  const [appliedKey, setAppliedKey] = useState('')
  if (view === 'agents' && appliedKey !== key) {
    const target = routeAgentId ? agents.find(agent => agent.id === routeAgentId) : undefined
    if (!routeAgentId) setAppliedKey(key)
    else if (target) { setAppliedKey(key); selectAgent(target) }
    else if (!isLoading) { setAppliedKey(key); selectAgent(null) }
  }
  // Once the arrival is applied, the address follows the selection on screen.
  useEffect(() => {
    if (view !== 'agents' || appliedKey !== key) return
    replaceRoute(selectedId ? { view: 'agents', agentId: selectedId } : { view: 'agents' })
  }, [view, appliedKey, key, selectedId])
  const selected = agents.find(agent => agent.id === selectedId) ?? null
  const needsRepo = draft.tools.some(tool => ['Repository read', 'GitHub read', 'Git workspace'].includes(tool))
  const githubConnected = resources?.github.status === 'connected'
  const canSave = draft.name.trim() && draft.mission.trim() && (!needsRepo || draft.repo_id)
  const selectedRepo = resources?.repos.find(repo => repo.id === draft.repo_id)

  function selectAgent(agent: Agent | null, create = false) {
    setCreating(create)
    setInspectorView('activity')
    setSelectedId(agent?.id ?? null)
    setDraft(agent
      ? {
          name: agent.name, mission: agent.mission, persona: agent.persona, skills: agent.skills,
          tools: agent.tools, repo_id: agent.repo_id, temperature: agent.temperature,
          max_tokens: agent.max_tokens, loop_enabled: agent.loop_enabled,
          loop_interval_minutes: agent.loop_interval_minutes, loop_task: agent.loop_task,
          loop_max_runs_per_day: agent.loop_max_runs_per_day,
          model: agent.model ?? '', suite: agent.suite ?? '', memory_namespace: agent.memory_namespace ?? '',
          one_liner: agent.one_liner_derived ? '' : agent.one_liner ?? '',
          output_channel: agent.output_channel ?? 'studio_inbox',
          kind: agent.kind_derived ? '' : agent.kind ?? '',
          use_when: agent.use_when_derived ? '' : agent.use_when ?? '',
          retired: agent.retired ?? false,
          handles: agent.handles ?? [],
        }
      : EMPTY_DRAFT)
  }

  function changeView(nextView: StudioView) {
    navigate({ view: nextView })
  }

  function manageAgent(agentId: string) {
    navigate({ view: 'agents', agentId })
  }

  function assignAgent(agentId: string) {
    navigate({ view: 'assignments', agentId })
  }

  // A review metric is a doorway into the existing inbox, not a second screen.
  function openReview(bucket: ReviewBucket | '') {
    navigate({ view: 'memory', review: bucket || 'all' })
  }

  function openAssignment(assignmentId: string) {
    navigate({ view: 'assignments', assignmentId })
  }

  function routeHandoff(from: string, to: string) {
    navigate({ view: 'handoffs', from, to: to || undefined })
  }

  const save = useMutation({
    mutationFn: async () => {
      if (selected) return api.updateAgent(selected.id, draft)
      return api.createAgent(draft)
    },
    onSuccess: ({ agent }) => {
      selectAgent(agent)
      qc.invalidateQueries({ queryKey: ['agents'] })
    },
  })
  const remove = useMutation({
    mutationFn: () => api.deleteAgent(selected!.id),
    onSuccess: () => {
      selectAgent(null)
      qc.invalidateQueries({ queryKey: ['agents'] })
    },
  })

  const activeCount = useMemo(() => agents.filter(agent => agent.status === 'running').length, [agents])
  const shownAgents = useMemo(() => {
    const filtered = sortAgents(filterAgents(agents, agentQuery, onlyQuiet), agentSort)
    return showRetired ? filtered : filtered.filter(agent => !agent.retired)
  }, [agents, agentQuery, onlyQuiet, agentSort, showRetired])
  const agentGroups = useMemo(() => groupAgentsByKind(shownAgents), [shownAgents])
  const quietCount = useMemo(() => agents.filter(noReviewedOutput).length, [agents])
  const retiredCount = useMemo(() => agents.filter(agent => agent.retired).length, [agents])

  const page = (() => {
    if (route.view === 'desk') return <Desk />
    if (route.view === 'record') return <BDRecord receiptId={route.receiptId} showRun={route.showRun} />
    if (view === 'home') return <MorningNote agents={agents} onDetails={() => navigate({ view: 'assignments' })} />
    if (view === 'bd') return <BDConductor />
    if (view === 'bots') return <Bots agents={agents} loading={isLoading} error={isError} agentId={route.view === 'bots' ? route.agentId : undefined} />
    if (view === 'signals') return <SignalJobs />
    if (view === 'jobs') return <Jobs agents={agents} loading={isLoading} agentError={isError} />
    if (view === 'meetings') return <ClientMeetings clientId={route.clientId} meetingId={route.meetingId} />
    if (view === 'projects') return <Projects />
    if (view === 'switchboard' && !(route.view === 'switchboard' && route.taskId)) return <Today key={key} agents={agents} loading={isLoading} agentError={isError} attention={route.view === 'switchboard' && route.attention} />
    if (view === 'switchboard' || view === 'history') {
      return <Switchboard key={key} title={view === 'history' ? 'Activity history' : 'System task'} agents={agents} loading={isLoading} agentError={isError}
        onViewChange={changeView} onManageAgent={manageAgent} onAssignAgent={assignAgent}
        onOpenAssignment={openAssignment} onOpenReview={openReview} initialTaskId={route.view === 'switchboard' ? route.taskId : undefined}
        initialAttention={(route.view === 'switchboard' || route.view === 'history') && route.attention}
        onTemplate={template => { selectAgent(null, true); setDraft(template); changeView('agents') }} />
    }

    if (view === 'activity') {
      return <ActivityOverview agents={agents} isLoading={isLoading} />
    }

    if (view === 'world') {
      return (
        <AgentWorldCanvas
          agents={agents}
          loading={isLoading}
          agentError={isError}
          onManageAgent={manageAgent}
          onAssignAgent={assignAgent}
          onOpenAssignment={openAssignment}
          onRouteHandoff={routeHandoff}
        />
      )
    }

    if (view === 'inbox') return <MemoryLog key={key} agents={agents} inbox ideaId={route.view === 'inbox' ? route.ideaId : undefined} source={route.view === 'inbox' ? route.source ?? 'slack' : 'slack'} />
    if (view === 'memory') {
      const review = route.view === 'memory' ? route.review : undefined
      return <MemoryLog key={key} agents={agents} source={route.view === 'memory' ? route.source : undefined} intent={review ? { bucket: review === 'all' ? '' : review } : undefined} />
    }

    if (view === 'assignments' || view === 'handoffs') {
      return (
        <WorkBoard
          key={key}
          agents={agents}
          view={view}
          onRouteHandoff={routeHandoff}
          initialAgentId={route.view === 'assignments' ? route.agentId : undefined}
          initialClientId={route.view === 'assignments' ? route.clientId : undefined}
          initialMeetingId={route.view === 'assignments' ? route.meetingId : undefined}
          initialAssignmentId={route.view === 'assignments' ? route.assignmentId : undefined}
          initialHandoffSourceId={route.view === 'handoffs' ? route.from : undefined}
          initialHandoffTargetId={route.view === 'handoffs' ? route.to : undefined}
        />
      )
    }

    return (
      <main className={`agent-directory flex h-full min-h-0 flex-col overflow-y-auto ${selected || creating ? 'md:grid md:grid-cols-[minmax(0,1fr)_minmax(350px,44%)] md:overflow-hidden' : ''}`}>
        <section ref={directory} className="min-w-0 shrink-0 md:overflow-y-auto">
          <PageHeader title="Agents" meta={<>
            <span className="inline-flex items-center gap-2"><i aria-hidden="true" className={`h-2 w-2 rounded-full ${miniState === 'online' ? 'bg-green-500' : miniState === 'offline' ? 'bg-red-500' : 'bg-neutral-600'}`} />{miniState === 'checking' ? 'Checking Mini…' : `Mini ${miniState}`}</span>
            <span>{activeCount} working</span>
          </>} actions={<button type="button" className="inline-flex min-h-12 items-center justify-center gap-2 rounded-xl px-4 text-sm font-medium" onClick={() => selectAgent(null, true)}><Plus size={18} aria-hidden="true" />New agent</button>} />
          <div className="px-4 pb-8 sm:px-5">
            <div className="my-3 flex flex-wrap items-center gap-2">
              <label className="flex min-w-0 flex-[1_1_180px] items-center gap-2 rounded-xl border border-neutral-700 bg-slate-950/40 px-3 text-slate-300"><Search size={18} aria-hidden="true" /><input type="search" aria-label="Find agent" value={agentQuery} onChange={event => setAgentQuery(event.target.value)} placeholder="Find an agent" className="min-h-12 w-full min-w-0 text-base text-white placeholder:text-slate-400" /></label>
              <select aria-label="Sort agents" value={agentSort} onChange={event => setAgentSort(event.target.value as ValueSort)} className="min-h-12 max-w-full border border-neutral-700 bg-neutral-900 px-3 text-sm text-white"><option value="reviewed">Least reviewed first</option><option value="runs">Most runs</option><option value="last_run">Last run</option><option value="name">Name</option></select>
              <button type="button" aria-pressed={onlyQuiet} onClick={() => setOnlyQuiet(!onlyQuiet)} className="min-h-12 rounded-xl px-3 text-sm text-slate-300 aria-pressed:bg-amber-300/15 aria-pressed:text-amber-100">No reviews in 14 days ({quietCount})</button>
              <button type="button" aria-pressed={showRetired} onClick={() => setShowRetired(!showRetired)} className="min-h-12 rounded-xl px-3 text-sm text-slate-300 aria-pressed:bg-cyan-300/15 aria-pressed:text-cyan-100">Show retired ({retiredCount})</button>
            </div>
            {isLoading && <p role="status">Loading agents…</p>}
            {isError && <p role="alert">Agents unavailable. <button className="min-h-12 px-3 text-cyan-200" onClick={() => void qc.invalidateQueries({ queryKey: ['agents'] })}>Retry</button></p>}
            <div className="flex w-full flex-col gap-6">
              {agentGroups.map(group => (
                <section key={group.id || 'unsorted'} aria-label={group.label} className="flex flex-col gap-3">
                  <h2 className="text-base font-semibold tracking-tight text-slate-100">{group.label}</h2>
                  <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,260px),1fr))] gap-3">
                    {group.agents.map(agent => {
                      const paused = pausedReviewLabel(agent)
                      return (
                        <button
                          key={agent.id}
                          onClick={() => selectAgent(agent)}
                          aria-pressed={selectedId === agent.id}
                          className="min-w-0 border border-neutral-700 bg-white/5 p-4 text-left transition-colors hover:bg-white/10 aria-pressed:border-cyan-200 aria-pressed:bg-cyan-200/10"
                        >
                          <div className="flex items-center justify-between gap-3">
                            <div className="min-w-0 break-words text-base font-medium text-white">{agent.name}</div>
                            {agent.retired ? <span className="text-sm text-slate-300">Retired</span> : <Status status={agent.status} />}
                          </div>
                          <p className="mt-1 line-clamp-2 break-words text-sm leading-relaxed text-slate-300">{resolveUseWhen(agent) || agent.mission}</p>
                          <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-300">
                            <span>{gitStanceLabel(agent)}</span>
                            {paused && <span className="text-amber-200">{paused}</span>}
                            {agent.loop_enabled && !paused && <span>Every {agent.loop_interval_minutes} min</span>}
                            {hasSlackGap(agent) && <span className="text-amber-200">{agent.output_channel_note}</span>}
                          </div>
                        </button>
                      )
                    })}
                  </div>
                </section>
              ))}
              {shownAgents.length === 0 && agents.length > 0 && (
                <p className="text-sm text-neutral-500">No agents match this filter.</p>
              )}
              {!isLoading && !isError && agents.length === 0 && <p className="text-sm text-slate-300">Choose New agent to create your first agent.</p>}
            </div>
          </div>
        </section>

        {(selected || creating) && <aside tabIndex={-1} ref={inspector} aria-label="Agent details" className="min-w-0 shrink-0 bg-neutral-950 md:min-h-0 md:overflow-y-auto">
          <button className="inline-flex min-h-12 items-center gap-1 px-4 text-cyan-200 md:hidden" onClick={() => {
            selectAgent(null)
            directory.current?.scrollIntoView({ block: 'start' })
          }}><ChevronLeft size={18} aria-hidden="true" />All agents</button>
          {selected && <div className="flex gap-2 border-b border-neutral-800 p-3" aria-label="Agent view">
            {(['activity', 'configuration'] as const).map(value => <button key={value} aria-pressed={inspectorView === value} onClick={() => setInspectorView(value)} className={`min-h-12 flex-1 rounded-xl px-3 text-sm ${inspectorView === value ? 'bg-neutral-800 text-white' : 'text-neutral-400'}`}>{value === 'activity' ? 'Activity' : 'Configuration'}</button>)}
          </div>}
          {selected && inspectorView === 'activity' ? <AgentTimeline key={selected.id} agent={selected} /> : <>
          <div className="border-b border-neutral-900 px-6 py-5">
            <div className="text-[10px] font-semibold tracking-[0.24em] uppercase text-neutral-500">{selected ? 'Agent controls' : 'New agent'}</div>
            <div className="mt-2 text-lg text-white">{selected?.name || 'Define a role'}</div>
          </div>
          <div className="space-y-4 px-5 py-4">
            <Field label="Name"><input value={draft.name} onChange={event => setDraft({ ...draft, name: event.target.value })} placeholder="Signal Scout" /></Field>
            <Field label="Mission"><textarea value={draft.mission} onChange={event => setDraft({ ...draft, mission: event.target.value })} placeholder="Describe what the agent should do and the outcome you want." rows={3} /></Field>
            <details key={selected?.id ?? 'new'} className="border-y border-neutral-800">
              <summary className="min-h-12 cursor-pointer py-3 text-base font-medium text-cyan-100">Advanced settings</summary>
              <div className="space-y-4 pb-5">
                {selected && <div className="flex flex-wrap items-center gap-2 text-sm text-slate-300">
                  <span>{productRepoLabel(selected)}</span>
                  <ChannelChip channel={selected.output_channel} note={selected.output_channel_note} />
                  <span>{valueGlance(selected)}</span>
                </div>}
                <p className="text-sm text-slate-300">Default model · {models?.default || 'Unavailable'}</p>
                <Field label="One-liner"><input value={draft.one_liner ?? ''} maxLength={ONE_LINER_MAX} onChange={event => setDraft({ ...draft, one_liner: event.target.value })} placeholder="What does this agent do?" /></Field>
                <Field label="Use when"><input value={draft.use_when ?? ''} maxLength={ONE_LINER_MAX} onChange={event => setDraft({ ...draft, use_when: event.target.value })} placeholder="When should someone pick this agent?" /></Field>
                <Field label="Kind">
                  <select aria-label="Kind" className="w-full border border-neutral-800 bg-neutral-900 px-3 py-2 text-sm text-white outline-none focus:border-cyan-500/60" value={draft.kind ?? ''} onChange={event => setDraft({ ...draft, kind: event.target.value as AgentKind | '' })}>
                    <option value="">Derive from repo/tools</option>
                    <option value="coding">Coding</option>
                    <option value="product">Product</option>
                    <option value="ops">Ops</option>
                  </select>
                </Field>
                <label className="flex min-h-12 items-center gap-2 text-sm text-neutral-300"><input type="checkbox" checked={Boolean(draft.retired)} onChange={event => setDraft({ ...draft, retired: event.target.checked })} className="accent-cyan-400" />Retired</label>
                <Field label="Handles"><input value={(draft.handles ?? []).join(', ')} onChange={event => setDraft({ ...draft, handles: event.target.value.split(',').map(tag => tag.trim()).filter(Boolean).slice(0, 12) })} placeholder="ci, review, brief" /></Field>
                <Field label="Output channel">
                  <select aria-label="Output channel" className="w-full border border-neutral-800 bg-neutral-900 px-3 py-2 text-sm text-white outline-none focus:border-cyan-500/60" value={draft.output_channel ?? 'studio_inbox'} onChange={event => setDraft({ ...draft, output_channel: event.target.value as OutputChannel })}>
                    {OUTPUT_CHANNELS.map(channel => <option key={channel.id} value={channel.id}>{channel.label}</option>)}
                  </select>
                </Field>
                {draft.output_channel === 'slack' && <p className="text-xs text-amber-200/90">Slack is a declared destination only. Nothing posts agent output to Slack yet, so results are delivered to the Studio inbox and the agent shows why.</p>}
                <Field label="Persona"><textarea value={draft.persona} onChange={event => setDraft({ ...draft, persona: event.target.value })} rows={3} /></Field>
                <div>
                  <div className="mb-2 text-sm font-medium text-slate-200">Skills</div>
                  <div className="flex flex-wrap gap-2">
                    {SKILL_LIBRARY.map(skill => {
                      const selectedSkill = draft.skills.includes(skill)
                      return <button key={skill} aria-pressed={selectedSkill} onClick={() => setDraft({ ...draft, skills: selectedSkill ? draft.skills.filter(item => item !== skill) : [...draft.skills, skill] })} className={`min-h-12 border px-3 py-2 text-sm ${selectedSkill ? 'border-cyan-400/60 bg-cyan-500/10 text-cyan-200' : 'border-neutral-800 text-neutral-500 hover:border-neutral-600'}`}>{skill}</button>
                    })}
                  </div>
                </div>
                <div>
                  <div className="mb-2 text-sm font-medium text-slate-200">Tools</div>
                  <div className="flex flex-wrap gap-2">
                    {TOOL_LIBRARY.map(tool => {
                      const selectedTool = draft.tools.includes(tool)
                      return <button key={tool} aria-pressed={selectedTool} onClick={() => setDraft({ ...draft, tools: selectedTool ? draft.tools.filter(item => item !== tool) : [...draft.tools, tool] })} className={`min-h-12 border px-3 py-2 text-sm ${selectedTool ? 'border-cyan-400/60 bg-cyan-500/10 text-cyan-200' : 'border-neutral-800 text-neutral-500 hover:border-neutral-600'}`}>{tool}</button>
                    })}
                  </div>
                  {needsRepo && <select aria-label="Repository" className="mt-3 w-full border border-neutral-800 bg-neutral-900 px-3 py-2 text-sm text-white outline-none focus:border-cyan-500/60" value={draft.repo_id} onChange={event => setDraft({ ...draft, repo_id: event.target.value })}>
                    <option value="">Choose repository</option>
                    {(resources?.repos ?? []).map(repo => <option key={repo.id} value={repo.id}>{repo.name}{repo.dirty ? ' · modified' : ''}</option>)}
                  </select>}
                  {needsRepo && selectedRepo && <p className="mt-2 break-words text-xs text-neutral-500">{selectedRepo.branch} · {selectedRepo.github_repo || 'local only'}</p>}
                  {draft.tools.includes('GitHub read') && <p className={`mt-2 text-xs ${githubConnected ? 'text-emerald-300/80' : 'text-amber-300/80'}`}>{githubConnected ? `Connected · @${resources.github.account} · read only` : `GitHub ${resources?.github.status ?? 'checking'}`}</p>}
                  {draft.tools.includes('Git workspace') && <p className={`mt-2 text-xs ${selectedRepo?.git_workspace?.eligible ? 'text-cyan-300/80' : 'text-amber-300/80'}`}>{selectedRepo?.git_workspace?.eligible ? 'Isolated worktrees · human approval required' : selectedRepo ? 'Git workspace blocked · verify repository remote' : 'Choose a repository for isolated worktrees'}</p>}
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <Field label="Temperature"><input type="number" min="0" max="1" step="0.05" value={draft.temperature} onChange={event => setDraft({ ...draft, temperature: Number(event.target.value) })} /></Field>
                  <Field label="Max tokens"><input type="number" min="128" max="2000" step="128" value={draft.max_tokens} onChange={event => setDraft({ ...draft, max_tokens: Number(event.target.value) })} /></Field>
                </div>
                <div className="border border-neutral-800 bg-neutral-900/50 p-4">
                  <div className="flex items-center justify-between gap-3"><div><div className="text-[10px] font-semibold tracking-[0.16em] uppercase text-cyan-400">Schedule</div><p className="mt-1 text-xs text-neutral-500">Repeat a task on the Mini.</p></div><button aria-pressed={draft.loop_enabled} onClick={() => setDraft({ ...draft, loop_enabled: !draft.loop_enabled })} className={`min-h-12 border px-3 py-2 text-sm ${draft.loop_enabled ? 'border-cyan-400/60 text-cyan-200' : 'border-neutral-700 text-neutral-500'}`}>{draft.loop_enabled ? 'Enabled' : 'Disabled'}</button></div>
                  {draft.loop_enabled && <div className="mt-4 space-y-3"><Field label="Recurring task"><textarea value={draft.loop_task} onChange={event => setDraft({ ...draft, loop_task: event.target.value })} rows={3} placeholder="Inspect the mounted repository and report only material changes." /></Field><div className="grid grid-cols-2 gap-3"><Field label="Every (minutes)"><input type="number" min="15" max="1440" value={draft.loop_interval_minutes} onChange={event => setDraft({ ...draft, loop_interval_minutes: Number(event.target.value) })} /></Field><Field label="Runs / day"><input type="number" min="1" max="48" value={draft.loop_max_runs_per_day} onChange={event => setDraft({ ...draft, loop_max_runs_per_day: Number(event.target.value) })} /></Field></div></div>}
                </div>
              </div>
            </details>
            {needsRepo && !draft.repo_id && <p className="text-sm text-amber-200">Choose a repository in Advanced settings.</p>}
            {draft.loop_enabled && <p className="text-sm text-amber-200">Scheduled every {draft.loop_interval_minutes} minutes, up to {draft.loop_max_runs_per_day} times a day.</p>}
            <button disabled={!canSave || save.isPending} onClick={() => save.mutate()} className="min-h-12 w-full rounded-xl bg-cyan-200 px-3 py-2.5 text-sm font-medium text-neutral-950 disabled:cursor-not-allowed disabled:opacity-40">{save.isPending ? 'Saving…' : selected ? 'Save agent' : 'Create agent'}</button>
            {save.isError && <p role="alert" className="text-xs text-red-300">{save.error.message}</p>}
            {selected && <button disabled={remove.isPending} onClick={() => { if (window.confirm(`Remove ${selected.name}?`)) remove.mutate() }} className="min-h-12 w-full px-3 py-2 text-sm text-red-200">Remove agent</button>}
            {remove.isError && <p role="alert" className="text-xs text-red-300">{remove.error.message}</p>}
          </div>

          </>}
        </aside>}
      </main>
    )
  })()

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="studio-toolbar-row relative z-30 flex shrink-0 items-center border-b border-neutral-900 px-3 py-2 sm:px-7">
        <StudioNav view={view} />
      </div>
      <div data-view={view} className="studio-surface min-h-0 flex-1 overflow-auto">
        <PanelBoundary key={view} name={VIEW_NAMES[view]}>{page}</PanelBoundary>
      </div>
    </div>
  )
}

function Status({ status }: { status: Agent['status'] }) {
  const color = status === 'running' ? 'bg-amber-400' : status === 'error' ? 'bg-red-500' : 'bg-green-500'
  return <span className="flex shrink-0 items-center gap-1.5 text-xs text-slate-200"><i aria-hidden="true" className={`h-2 w-2 rounded-full ${color}`} />{status === 'error' ? 'Failed' : status === 'running' ? 'Working' : 'Ready'}</span>
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return <label className="agent-field block"><span className="mb-2 block text-sm font-medium text-slate-200">{label}</span>{children}</label>
}

