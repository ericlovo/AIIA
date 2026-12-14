import { useQuery } from '@tanstack/react-query'
import { ChevronDown } from 'lucide-react'
import { api } from '../lib/api'

export function TopBar() {
  const { data: health, isError: healthError } = useQuery({
    queryKey: ['health'],
    queryFn: api.health,
    refetchInterval: 15_000,
  })
  const { data: monitor, isError: monitorError } = useQuery({
    queryKey: ['monitor'],
    queryFn: api.monitor,
    refetchInterval: 15_000,
  })

  const services = monitor?.services ? Object.values(monitor.services) : []
  const integrations = services.filter(s => s.id !== 'aiia' && s.id !== 'ollama')
  // Tri-state for status so we don't lie by defaulting to "down" during load
  const brainState = healthError ? 'unknown' : !health ? 'loading' : health.aiia?.status === 'online' ? 'up' : health.aiia?.status === 'offline' ? 'down' : 'unknown'
  const ollamaState = healthError ? 'unknown' : !health ? 'loading' : health.ollama?.status === 'online' ? 'up' : health.ollama?.status === 'offline' ? 'down' : 'unknown'

  return (
    <details className="studio-status shrink-0">
      <summary aria-label="AIIA Studio service status" title="Service status" className="flex min-h-11 min-w-11 cursor-pointer list-none items-center justify-center gap-1.5 rounded-xl text-sm [&::-webkit-details-marker]:hidden">
        <span className="font-semibold text-white">AIIA<span className="hidden font-normal text-slate-300 sm:inline"> Studio</span></span>
        <ChevronDown size={14} aria-hidden="true" />
      </summary>
      <div role="region" aria-label="Service status" tabIndex={0} className="service-health absolute left-0 top-full mt-1 grid gap-3 p-4 text-sm">
        <div className="flex items-baseline justify-between gap-2 border-b border-white/15 pb-2">
          <strong className="font-medium">Service status</strong>
          <span className="text-xs text-slate-300">Shared workspace</span>
        </div>
        <Pill
          dot={brainState === 'up' ? 'green' : brainState === 'down' ? 'red' : 'gray'}
          label={brainState === 'loading' ? 'checking brain…' : brainState === 'up' ? 'brain online' : brainState === 'unknown' ? 'brain status unavailable' : 'brain down'}
        />
        <Pill
          dot={ollamaState === 'up' ? 'green' : ollamaState === 'down' ? 'amber' : 'gray'}
          label={ollamaState === 'loading' ? 'checking ollama…' : ollamaState === 'up' ? 'ollama ready' : ollamaState === 'unknown' ? 'ollama status unverified' : 'ollama unavailable'}
        />
        {monitorError || integrations.length === 0 ? (
          <Pill dot="gray" label={!monitorError && !monitor ? 'checking integrations…' : 'integration status unavailable'} />
        ) : integrations.map(service => (
          <Pill key={service.id}
            dot={service.configured === false || service.status === 'not_configured' || service.status === 'unknown' ? 'gray' : service.status === 'online' ? 'green' : service.status === 'offline' ? 'red' : 'amber'}
            label={service.configured === false || service.status === 'not_configured'
              ? `${service.name}: Not configured`
              : `${service.name}: ${service.status}`}
          />
        ))}
      </div>
    </details>
  )
}

function Pill({ dot, label }: { dot: 'green' | 'amber' | 'red' | 'gray'; label: string }) {
  const dotColor = {
    green: 'bg-green-500',
    amber: 'bg-amber-500',
    red: 'bg-red-500',
    gray: 'bg-slate-400',
  }[dot]
  return (
    <div className="flex items-center gap-2.5 text-slate-200">
      <span className={`w-1.5 h-1.5 shrink-0 rounded-full ${dotColor}`} />
      <span>{label}</span>
    </div>
  )
}
