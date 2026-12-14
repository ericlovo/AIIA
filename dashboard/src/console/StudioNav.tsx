import { useEffect, useRef, type MouseEvent } from 'react'
import { Bot, Briefcase, ChevronDown, FlaskConical, Home, LayoutGrid } from 'lucide-react'
import { PanelBoundary } from './ErrorBoundary'
import { TopBar } from './TopBar'
import { formatRoute, PRIMARY_VIEWS, VIEWS, type StudioView } from './studioRoute'
import { navigate } from './useStudioRoute'

const TAB_ICON = {
  home: Home,
  assignments: Briefcase,
  bd: FlaskConical,
  bots: Bot,
} as const

/**
 * Each page is a link with its own address. Both disclosures live in the
 * toolbar so they can share keyboard and outside-click dismissal.
 * Phone widths pin the primary links to the bottom; a native companion should
 * mirror PRIMARY_VIEWS.
 */
export function StudioNav({ view }: { view: StudioView }) {
  const toolbar = useRef<HTMLElement>(null)
  const advanced = VIEWS.filter(item => !(PRIMARY_VIEWS as readonly StudioView[]).includes(item.id))
  const activeAdvanced = advanced.find(item => item.id === view)

  useEffect(() => {
    const closeOutside = (event: Event) => {
      const menu = toolbar.current?.querySelector<HTMLDetailsElement>('details[open]')
      if (menu && !menu.contains(event.target as Node)) menu.open = false
    }
    document.addEventListener('pointerdown', closeOutside)
    document.addEventListener('focusin', closeOutside)
    return () => {
      document.removeEventListener('pointerdown', closeOutside)
      document.removeEventListener('focusin', closeOutside)
    }
  }, [])
  useEffect(() => {
    const menu = toolbar.current?.querySelector<HTMLDetailsElement>('details[open]')
    if (menu) menu.open = false
  }, [view])

  function open(event: MouseEvent<HTMLAnchorElement>, id: StudioView) {
    // Keep new-tab and new-window clicks native. A plain click on the current
    // view resets any arrival filter.
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
    event.preventDefault()
    const menu = event.currentTarget.closest('details')
    if (menu) {
      menu.open = false
      menu.querySelector('summary')?.focus()
    }
    navigate({ view: id })
  }

  return (
    <header ref={toolbar} className="studio-toolbar relative flex w-full min-w-0 items-center" onKeyDown={event => {
      if (event.key !== 'Escape') return
      const menu = event.currentTarget.querySelector<HTMLDetailsElement>('details[open]')
      if (menu) {
        menu.open = false
        menu.querySelector('summary')?.focus()
      }
    }}>
      <PanelBoundary name="top bar"><TopBar /></PanelBoundary>
      <nav aria-label="Studio" className="studio-tabs flex min-w-0 flex-1 items-center gap-1">
        <div className="studio-links studio-tabs-primary grid min-w-0 flex-1 gap-1 sm:flex">
          {PRIMARY_VIEWS.map(id => {
            const Icon = TAB_ICON[id]
            const label = VIEWS.find(item => item.id === id)?.label ?? id
            return (
              <a key={id} href={formatRoute({ view: id })} aria-current={view === id ? 'page' : undefined}
                onClick={event => open(event, id)}
                className={`studio-tab flex min-h-11 min-w-0 items-center justify-center text-xs sm:px-4 sm:text-sm${view === id ? ' is-current' : ''}`}>
                <Icon className="studio-tab-icon" size={18} aria-hidden="true" />
                <span>{label}</span>
              </a>
            )
          })}
        </div>
        <details className="studio-more relative shrink-0">
          <summary aria-label="Studio tools" title={activeAdvanced?.label || 'Studio tools'}
            className={`studio-tab flex min-h-11 min-w-11 cursor-pointer list-none items-center justify-center gap-2 text-sm sm:px-3 [&::-webkit-details-marker]:hidden${activeAdvanced ? ' is-current' : ''}`}>
            <LayoutGrid size={18} aria-hidden="true" />
            <span className="studio-more-wide">{activeAdvanced?.label || 'More'}</span>
            <span className="studio-more-compact">More</span>
            <ChevronDown size={14} className="studio-more-chevron" aria-hidden="true" />
          </summary>
          <div className="studio-more-panel absolute right-0 top-full mt-1 p-2">
            {advanced.map(item => (
              <a key={item.id} href={formatRoute({ view: item.id })} onClick={event => open(event, item.id)}
                aria-current={view === item.id ? 'page' : undefined} className="flex min-h-11 items-center px-3 text-sm">
                {item.label}
              </a>
            ))}
          </div>
        </details>
      </nav>
    </header>
  )
}
