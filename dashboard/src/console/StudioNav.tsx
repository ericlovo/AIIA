import { useEffect, useRef, type MouseEvent } from 'react'
import { ChevronDown, LayoutGrid } from 'lucide-react'
import { PanelBoundary } from './ErrorBoundary'
import { TopBar } from './TopBar'
import { formatRoute, VIEWS, type StudioView } from './studioRoute'
import { navigate } from './useStudioRoute'

const primary: StudioView[] = ['home', 'assignments', 'bd', 'bots']
const advanced = VIEWS.filter(item => !primary.includes(item.id))

/**
 * Each page is a link with its own address. Both disclosures live in the
 * toolbar so they can share keyboard and outside-click dismissal.
 */
export function StudioNav({ view }: { view: StudioView }) {
  const toolbar = useRef<HTMLElement>(null)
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
      <nav aria-label="Studio" className="flex min-w-0 flex-1 items-center gap-1">
        <div className="studio-links grid min-w-0 flex-1 gap-1 sm:flex">
          {primary.map(id => (
            <a key={id} href={formatRoute({ view: id })} aria-current={view === id ? 'page' : undefined}
              onClick={event => open(event, id)}
              className="flex min-h-11 items-center justify-center text-xs sm:px-4 sm:text-sm">
              {VIEWS.find(item => item.id === id)?.label}
            </a>
          ))}
        </div>
        <details className="shrink-0">
          <summary aria-label="Studio tools" title={activeAdvanced?.label || 'Studio tools'}
            className="flex min-h-11 min-w-11 cursor-pointer list-none items-center justify-center gap-2 text-sm sm:px-3 [&::-webkit-details-marker]:hidden">
            <LayoutGrid size={18} aria-hidden="true" />
            <span className="hidden sm:inline">{activeAdvanced?.label || 'More'}</span>
            <ChevronDown size={14} className="hidden sm:block" aria-hidden="true" />
          </summary>
          <div className="absolute right-0 top-full mt-1 p-2">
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
