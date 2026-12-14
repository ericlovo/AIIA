import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { api, type Agent, type StudioRun } from '../lib/api'
import { formatRoute } from './studioRoute'
import { AgentOutput } from './Bots'

export function AgentTimeline({ agent }: { agent: Agent }) {
  const [status, setStatus] = useState('')
  const activity = useQuery({ queryKey: ['studio-activity', agent.id, '', status], queryFn: () => api.studioActivity(agent.id, '', status), refetchInterval: 10_000, retry: false })
  return <section aria-label={`${agent.name} activity`} className="px-5 py-5 text-sm text-neutral-300">
    <h2 className="mb-3 break-words text-lg text-white">{agent.name}</h2>
    <p className="break-words">{agent.one_liner || agent.use_when || agent.mission}</p>
    <div className="mt-4 flex flex-wrap items-center gap-2">
      <a className="inline-flex min-h-12 flex-1 items-center justify-center rounded-xl bg-cyan-200 px-3 font-semibold text-slate-950" href={formatRoute({ view: 'bots', agentId: agent.id })}>{agent.retired || agent.status === 'running' ? 'View results' : 'Give a task'}</a>
      {!agent.retired && <a className="inline-flex min-h-12 flex-1 items-center justify-center rounded-xl bg-white/10 px-3 text-white" href={formatRoute({ view: 'assignments', agentId: agent.id })}>Assign work</a>}
    </div>
    {(agent.last_result || agent.last_error) && <section className="mt-4">
      <h3 className="mb-2 font-medium text-white">{agent.last_error ? 'Last run failed' : 'Latest result'}</h3>
      <AgentOutput text={agent.last_error || agent.last_result} preview error={Boolean(agent.last_error)} />
    </section>}
    <label className="mt-4 flex flex-wrap items-center gap-3 text-sm text-slate-300">Run status<select className="min-h-12 min-w-0 flex-1 border border-neutral-700 bg-neutral-900 px-3 text-sm text-white" value={status} onChange={event => setStatus(event.target.value)}><option value="">All recorded runs</option><option value="failed">Failed</option><option value="completed">Completed</option></select></label>
    {activity.isPending && <p role="status" className="mt-4">Loading activity...</p>}
    {activity.isError && <p role="alert" className="mt-4 text-red-300">Activity unavailable. <button className="min-h-12 px-2 underline" onClick={() => void activity.refetch()}>Retry</button></p>}
    {activity.data && <p className="my-4 text-xs text-neutral-500">{activity.data.runs.length} recent recorded runs</p>}
    {activity.data?.runs.length === 0 && <p className="py-4 text-neutral-500">No recorded runs in this view.</p>}
    <ol className="divide-y divide-neutral-800">{activity.data?.runs.map(run => <TimelineRun key={run.id} run={run} />)}</ol>
  </section>
}

function TimelineRun({ run }: { run: StudioRun }) {
  const [open, setOpen] = useState(false)
  const detail = useQuery({ queryKey: ['studio-run', run.id], queryFn: () => api.studioRun(run.id), enabled: open, retry: false })
  const tokens = run.input_tokens != null && run.output_tokens != null ? (run.input_tokens + run.output_tokens).toLocaleString() : 'Unrecorded'
  return <li className="py-4">
    <details onToggle={event => setOpen(event.currentTarget.open)}>
      <summary className="min-h-12 cursor-pointer break-words"><span className={run.status === 'failed' ? 'text-red-300' : 'text-emerald-300'}>{run.status === 'failed' ? 'Failed' : 'Completed'}</span><span className="ml-2 text-xs text-neutral-400">{new Date(run.at).toLocaleString()}</span></summary>
      {open && detail.isPending && <p role="status">Loading run...</p>}
      {open && detail.isError && <p role="alert" className="text-red-300">Run unavailable. <button className="min-h-12 px-2 underline" onClick={() => void detail.refetch()}>Retry</button></p>}
      {open && detail.data && <div className="space-y-3 py-3">
        <div><h3 className="text-sm text-slate-400">Task</h3><AgentOutput text={detail.data.run.task || 'Task unrecorded'} /></div>
        <div><h3 className="text-sm text-slate-400">{detail.data.run.error ? 'What went wrong' : 'Result'}</h3><AgentOutput text={detail.data.run.error || detail.data.run.result || 'No output recorded'} error={Boolean(detail.data.run.error)} /></div>
        {run.assignment_id && <a href={formatRoute({ view: 'assignments', assignmentId: run.assignment_id })} className="inline-flex min-h-12 items-center text-cyan-200 underline">Open assignment</a>}
      </div>}
      <details>
        <summary className="min-h-12 cursor-pointer py-3 text-cyan-200">Run details</summary>
        <p className="break-words text-sm text-slate-300">{run.trigger} · {run.model || 'Model unrecorded'} · {tokens} tokens</p>
      </details>
    </details>
  </li>
}
