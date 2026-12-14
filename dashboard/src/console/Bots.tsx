import { useEffect, useRef, useState } from 'react'
import { useIsMutating, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api, type Agent } from '../lib/api'
import { Search, ArrowUpRight, Aperture, Boxes, Orbit, Radar, ChevronLeft, History, Play, Settings2 } from 'lucide-react'
import { resolveKind, KIND_LABELS } from './agentRoster'
import { readableError, RUN_TASK_MAX_LENGTH, truncateText } from './agentConfig'
import { PageHeader } from './PageHeader'
import { formatRoute } from './studioRoute'
import './AgentControls.css'

function purpose(agent: Agent) { return agent.one_liner?.trim() || agent.use_when?.trim() || agent.mission }
function status(agent: Agent, pending = false) { return pending || agent.status === 'running' ? 'Working' : agent.status === 'error' ? 'Needs attention' : agent.retired ? 'Retired' : 'Ready' }
const roleIcons = { coding: Boxes, product: Orbit, ops: Radar, '': Aperture }
const focus = 'focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-cyan-300'

// Keep plain-language answers readable. Machine output stays available verbatim on demand.
const technicalOutput = /^[ \t]*(?:```(?:python|py|json)|Traceback \(most recent call last\)|from \S+ import |import \w+|(?:async )?def \w+\(|python3? |print\(|\{\s*["'}]|\[\s*["'{[])/im

export function AgentOutput({ text, preview = false, error = false }: { text: string; preview?: boolean; error?: boolean }) {
  const message = error ? readableError(text) : text
  const technical = technicalOutput.test(text) || (error && /^[a-z]+(?:_\w+)+$/.test(text))
  if (!technical) return <p className="whitespace-pre-wrap break-words">{preview ? truncateText(message) : message}</p>

  let summary = message !== text ? message : ''
  if (text.trimStart().startsWith('{')) {
    try {
      const record = JSON.parse(text)
      summary = [record.summary, record.answer, record.message, record.recommendation].find(value => typeof value === 'string' && !technicalOutput.test(value)) || ''
    } catch { /* The original output remains available even if it was incomplete. */ }
  }
  const offset = text.search(technicalOutput)
  if (!summary && offset > 0) summary = text.slice(0, offset).trim()
  return <>
    {summary && <p className="whitespace-pre-wrap break-words">{preview ? truncateText(summary) : summary}</p>}
    <details key={text}>
      <summary className="min-h-12 cursor-pointer py-3 font-medium text-cyan-200">{error ? 'Error details' : 'Technical details'}</summary>
      <pre className="max-h-72 overflow-auto whitespace-pre-wrap break-words rounded-xl bg-neutral-950 p-3 text-sm">{text}</pre>
    </details>
  </>
}

function TaskPanel({ agent }: { agent: Agent }) {
  const qc = useQueryClient()
  const draftKey = ['bot-task', agent.id]
  const { data: draft } = useQuery({ queryKey: draftKey, queryFn: () => ({ task: '', error: '' }), initialData: { task: '', error: '' }, staleTime: Infinity, gcTime: Infinity, refetchOnWindowFocus: false })
  const task = draft.task
  const setTask = (text: string) => qc.setQueryData(draftKey, { ...draft, task: text })
  const lock = useRef(false)
  const heading = useRef<HTMLHeadingElement>(null)
  const latest = useRef<HTMLHeadingElement>(null)
  function showTask() {
    heading.current?.focus({ preventScroll: true })
    heading.current?.scrollIntoView({ block: 'start' })
  }
  useEffect(showTask, [agent.id])
  const mutationKey = ['agent-run', agent.id]
  const pending = useIsMutating({ mutationKey }) > 0
  const run = useMutation({
    mutationKey,
    mutationFn: ({ text }: { text: string; context: string }) => api.runAgent(agent.id, text),
    onMutate: () => { qc.setQueryData<{ task: string; error: string }>(draftKey, old => ({ task: old?.task ?? '', error: '' })) },
    onSuccess: ({ agent: updated }, submitted) => {
      qc.setQueryData<{ agents: Agent[] }>(['agents'], old => old ? { ...old, agents: old.agents.map(item => item.id === updated.id ? updated : item) } : { agents: [updated] })
      qc.setQueryData<{ task: string; error: string }>(draftKey, old => ({ task: old?.task.trim() === submitted.context ? '' : old?.task ?? '', error: '' }))
    },
    onError: (error) => { qc.setQueryData<{ task: string; error: string }>(draftKey, old => ({ task: old?.task ?? '', error: error.message })) },
    onSettled: () => {
      lock.current = false
      void qc.invalidateQueries({ queryKey: ['agents'] })
      void qc.invalidateQueries({ queryKey: ['bot-history', agent.id] })
      void qc.invalidateQueries({ queryKey: ['studio-activity'] })
    },
  })
  const busy = pending || agent.status === 'running'
  const taskText = (useCaseTask = '') => useCaseTask ? `${useCaseTask}${task.trim() ? `\n\nAdditional context:\n${task.trim()}` : ''}` : task.trim()
  const submit = (useCaseTask = '') => {
    const text = taskText(useCaseTask)
    if (!text || text.length > RUN_TASK_MAX_LENGTH || busy || lock.current || agent.retired) return
    lock.current = true
    run.mutate({ text, context: task.trim() })
  }
  const useCases = agent.use_cases?.slice(0, 3) ?? []
  return <section aria-label={`${agent.name} interaction`} className="min-w-0 rounded-xl border border-neutral-700 bg-neutral-900/50 p-4 sm:p-5">
    <div className="flex items-center justify-between gap-3">
      <div className="min-w-0">
        <h2 ref={heading} tabIndex={-1} className="scroll-mt-20 md:scroll-mt-8 break-words text-xl font-semibold tracking-tight text-white">{agent.name}</h2>
        <span className="bot-state mt-1" data-state={status(agent, pending)}>{status(agent, pending)}</span>
      </div>
      <button type="button" className="inline-flex min-h-12 shrink-0 items-center gap-2 rounded-xl bg-white/10 px-3 text-sm text-cyan-100" onClick={() => {
        latest.current?.focus({ preventScroll: true })
        latest.current?.scrollIntoView({ block: 'start' })
      }}><History size={18} aria-hidden="true" />{run.isSuccess && !busy ? 'New result' : 'Results'}</button>
    </div>
    <p className="mt-2 break-words text-sm leading-relaxed text-slate-300">{purpose(agent)}</p>
    <form className="mt-4" onSubmit={event => { event.preventDefault(); submit() }}>
      <label className="block break-words text-sm font-medium text-white">What should {agent.name} do?
        <textarea value={task} onChange={event => setTask(event.target.value)} disabled={busy || agent.retired} rows={2} maxLength={RUN_TASK_MAX_LENGTH} placeholder={useCases.length ? 'Write a task or add context for a shortcut.' : 'Describe the task and the result you want.'} className={`mt-2 block w-full resize-y rounded-lg border border-neutral-700 bg-neutral-950 p-3 text-base font-normal text-white placeholder:text-slate-400 disabled:opacity-60 ${focus}`} />
      </label>
      <button disabled={!task.trim() || busy || agent.retired} type="submit" className={`mt-2 min-h-12 w-full rounded-xl bg-cyan-200 px-5 text-base font-semibold text-slate-950 disabled:cursor-not-allowed disabled:opacity-50 ${focus}`}>{busy ? 'Working...' : 'Send task'}</button>
      {busy && <p role="status" className="mt-3 text-sm text-slate-300">{agent.name} is working. You can open another bot while this finishes.</p>}
      {agent.retired && <p className="mt-3 text-sm text-slate-300">This bot is retired. You can still review its results.</p>}
      {draft.error && <div role="alert" className="mt-3 break-words text-sm text-red-200">
        <p>Task request failed. Your draft is saved here. Check the bot’s status before trying again.</p>
        <AgentOutput text={draft.error} error />
      </div>}
    </form>
    {useCases.length > 0 && <section aria-label="Use cases" className="mt-4">
      <h3 className="text-sm font-medium text-slate-200">Shortcuts run immediately{task.trim() ? ' with your text' : ''}</h3>
      <div className="mt-2 flex flex-wrap gap-2">{useCases.map((item, index) => <button key={index} type="button" disabled={busy || agent.retired || taskText(item.task).length > RUN_TASK_MAX_LENGTH} onClick={() => submit(item.task)} className={`inline-flex min-h-12 max-w-full items-center gap-2 rounded-xl border border-cyan-200/25 bg-cyan-200/5 px-3 py-2 text-left text-sm text-cyan-100 disabled:cursor-not-allowed disabled:opacity-40 ${focus}`}><Play size={15} className="shrink-0" aria-hidden="true" /><span className="break-words">{item.label}</span></button>)}</div>
    </section>}
    <section aria-label="Latest result" className="mt-5 border-t border-neutral-800 pt-4">
      <div className="flex items-center justify-between gap-2">
        <h3 ref={latest} tabIndex={-1} className="scroll-mt-4 text-base font-medium text-white">Latest result</h3>
        <button type="button" className="min-h-12 px-2 text-sm text-cyan-200" onClick={showTask}>Back to task</button>
      </div>
      {agent.last_run_at && <time className="block text-sm text-slate-400" dateTime={agent.last_run_at}>{new Date(agent.last_run_at).toLocaleString()}</time>}
      {agent.last_error ? <div role="alert" className="mt-3 text-sm text-red-200">Last run failed. <AgentOutput text={agent.last_error} error /></div> : <div aria-live="polite" className="mt-3 text-base leading-relaxed text-slate-100"><AgentOutput text={agent.last_result?.trim() || 'No result yet. Give this bot its first task.'} /></div>}
    </section>
    <a className={`mt-2 inline-flex min-h-12 items-center gap-2 text-sm text-slate-300 hover:text-cyan-200 ${focus}`} href={formatRoute({ view: 'agents', agentId: agent.id })}><Settings2 size={16} aria-hidden="true" />Activity and settings</a>
    <BotHistory key={agent.id} agent={agent} />
  </section>
}

function BotHistory({ agent }: { agent: Agent }) {
  const [offset, setOffset] = useState(0)
  const history = useQuery({ queryKey: ['bot-history', agent.id, offset], queryFn: () => api.botHistory(agent.id, offset), refetchInterval: 10_000, retry: false })
  return <section aria-label="History" className="mt-6 border-t border-neutral-800 pt-5">
    <h3 className="text-base font-medium text-white">History</h3>
    {history.isPending && <p role="status" className="mt-3 text-sm text-neutral-400">Loading history...</p>}
    {history.isError && <p role="alert" className="mt-3 text-sm text-red-300">History unavailable. <button className={`min-h-12 px-2 underline ${focus}`} onClick={() => void history.refetch()}>Retry history</button></p>}
    {history.data && <>
      <p className="mt-2 text-xs text-neutral-400">{history.data.total ? `${offset + 1}–${offset + history.data.runs.length} of ${history.data.total} runs · Newest first` : 'Your task history will appear here.'}</p>
      <ol className="mt-3 divide-y divide-neutral-800">{history.data.runs.map(run => <li key={run.id} className="py-3">
        <details>
          <summary className={`min-h-12 cursor-pointer break-words text-sm ${focus}`}><span className={run.status === 'failed' ? 'text-red-300' : 'text-emerald-300'}>{run.status === 'failed' ? 'Failed' : 'Completed'}</span> <time className="text-xs text-neutral-400" dateTime={run.at}>{new Date(run.at).toLocaleString()}</time><span className="mt-1 block truncate text-neutral-300">{technicalOutput.test(run.task || '') ? 'View task' : run.task || 'Task unrecorded'}</span></summary>
          <div className="mt-3 space-y-3 text-sm">
            <div><h4 className="mb-1 text-slate-400">Task</h4><AgentOutput text={run.task || 'Task unrecorded'} /></div>
            <div className={run.status === 'failed' ? 'text-red-200' : 'text-slate-100'}><h4 className="mb-1 text-slate-400">Result</h4><AgentOutput text={run.error || run.result || 'No result recorded.'} error={Boolean(run.error)} /></div>
          </div>
        </details>
      </li>)}</ol>
      {(offset > 0 || offset + history.data.runs.length < history.data.total) && <div className="mt-3 flex gap-3"><button className={`min-h-12 px-3 text-sm text-cyan-200 disabled:opacity-40 ${focus}`} disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - history.data.limit))}>Newer runs</button><button className={`min-h-12 px-3 text-sm text-cyan-200 disabled:opacity-40 ${focus}`} disabled={offset + history.data.runs.length >= history.data.total} onClick={() => setOffset(offset + history.data.limit)}>Older runs</button></div>}
    </>}
  </section>
}

function BotTile({ agent, selected }: { agent: Agent; selected: boolean }) {
  const pending = useIsMutating({ mutationKey: ['agent-run', agent.id] }) > 0
  const kind = resolveKind(agent)
  const Icon = roleIcons[kind]
  return <a data-kind={kind} href={formatRoute({ view: 'bots', agentId: agent.id })} aria-label={`Open ${agent.name}`} aria-current={selected ? 'page' : undefined} className={`bot-tile block min-w-0 rounded-xl border p-5 transition-colors ${focus} ${selected ? 'border-cyan-400 bg-cyan-950/30' : 'border-neutral-800 bg-neutral-900/40 hover:border-neutral-600'}`}>
    <div className="bot-tile-top">
      <span aria-hidden="true" className="bot-emblem"><Icon size={24} strokeWidth={1.5} /></span>
      <span className="bot-state" data-state={status(agent, pending)}>{status(agent, pending)}</span>
    </div>
    <h2 className="bot-name">{agent.name}</h2>
    <p className="mt-4 line-clamp-2 break-words text-sm leading-relaxed text-neutral-300">{purpose(agent)}</p>
    <div className="bot-foot"><span>{kind ? KIND_LABELS[kind] : 'General'}</span><ArrowUpRight size={16} aria-hidden="true" /></div>
    {agent.last_run_at && <p className="bot-recent">Last activity · <time dateTime={agent.last_run_at}>{new Date(agent.last_run_at).toLocaleDateString()}</time></p>}

  </a>
}

export function Bots({ agents, loading, error, agentId }: { agents: Agent[]; loading: boolean; error: boolean; agentId?: string }) {
  const qc = useQueryClient()
  const selected = agents.find(agent => agent.id === agentId)
  const visible = agents.filter(agent => !agent.retired || agent.id === agentId)
  const [search, setSearch] = useState('')
  const term = search.trim().toLowerCase()
  const matches = visible.filter(agent => [agent.name, purpose(agent), agent.suite, KIND_LABELS[resolveKind(agent)]].some(text => text?.toLowerCase().includes(term)))
  return <main className="bots-page h-full min-h-0 overflow-y-auto bg-neutral-950 text-neutral-200">
    {!selected && <PageHeader title="Bots" meta={!loading && !error && <span>{visible.length} bots · {visible.filter(agent => agent.status === 'running').length} working</span>} />}
    {loading && <p role="status" className="px-5 py-6 sm:px-7">Loading bots...</p>}
    {error && <div role="alert" className="px-5 py-6 text-sm text-red-300 sm:px-7">Bots unavailable. <button className={`min-h-12 px-3 underline ${focus}`} onClick={() => void qc.invalidateQueries({ queryKey: ['agents'] })}>Retry</button></div>}
    {!loading && !error && <div className={`grid min-w-0 gap-4 px-4 py-3 sm:px-5 ${selected ? 'bot-workspace md:h-full md:grid-cols-[minmax(250px,34%)_minmax(0,1fr)] md:grid-rows-1' : ''}`}>
      <section aria-label="Choose a bot" className={`min-w-0 ${selected ? 'md:overflow-y-auto md:p-1.5' : ''}`}>
        <label className="bot-search"><Search size={17} aria-hidden="true" /><input aria-label="Find a bot" type="search" placeholder="Find a bot by name or purpose" value={search} onChange={event => setSearch(event.target.value)} /></label>
        {visible.length > 0 && !matches.length && <p role="status">No matching bots. <button className="min-h-12 px-2 underline" onClick={() => setSearch('')}>Clear search</button></p>}
        {!visible.length && <p className="text-sm text-neutral-400">No active bots available. <a className={`inline-flex min-h-12 items-center text-cyan-300 ${focus}`} href={formatRoute({ view: 'agents' })}>Open agent settings</a></p>}
        <div className={`grid min-w-0 gap-4 ${selected ? 'sm:grid-cols-2 md:grid-cols-1' : 'sm:grid-cols-2 md:grid-cols-3 xl:grid-cols-4'}`}>{matches.map(agent => <BotTile key={agent.id} agent={agent} selected={agent.id === agentId} />)}</div>
      </section>
      {selected && <div key={selected.id} className="min-w-0 max-md:row-start-1 md:overflow-y-auto md:p-1.5">
        <a href={formatRoute({ view: 'bots' })} className="inline-flex min-h-12 items-center gap-1 text-cyan-200 md:hidden"><ChevronLeft size={20} aria-hidden="true" />All bots</a>
        <TaskPanel agent={selected} />
      </div>}
      {agentId && !selected && <p role="alert" className="text-sm text-amber-200">This bot is unavailable. Choose another bot.</p>}
    </div>}
  </main>
}
