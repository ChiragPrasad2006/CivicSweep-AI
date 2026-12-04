import { RefreshCw, Route } from 'lucide-react';
import type { WsConnectionState } from '../hooks/useLiveSocket';
import type { DashboardTab } from '../types';

interface AppHeaderProps {
  activeTab: DashboardTab;
  onTabChange: (tab: DashboardTab) => void;
  wsStatus: WsConnectionState;
  optimizing: boolean;
  refreshing: boolean;
  onOptimize: () => void;
  onRefresh: () => void;
}

const TABS: { id: DashboardTab; label: string }[] = [
  { id: 'map', label: 'Command' },
  { id: 'zones', label: 'CCTV zones' },
  { id: 'analytics', label: 'Routing analytics' },
];

export function AppHeader({
  activeTab,
  onTabChange,
  wsStatus,
  optimizing,
  refreshing,
  onOptimize,
  onRefresh,
}: AppHeaderProps) {
  const live = wsStatus === 'live';

  return (
    <header className="flex flex-wrap items-stretch gap-x-6 border-b border-rule bg-surface px-4">
      <div className="flex items-center gap-3 py-2.5">
        {/* Wordmark: a case-file tab */}
        <span aria-hidden="true" className="flex h-7 w-7 items-center justify-center rounded-case bg-ink">
          <span className="h-3 w-3 border-2 border-surface" />
        </span>
        <div className="leading-tight">
          <div className="text-section font-bold">CivicSweep</div>
          <div className="text-meta text-ink-muted">BBMP waste enforcement</div>
        </div>
      </div>

      <nav aria-label="Views" className="order-3 flex w-full items-stretch gap-5 border-t border-rule md:order-none md:w-auto md:border-t-0">
        {TABS.map((tab) => {
          const active = tab.id === activeTab;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => onTabChange(tab.id)}
              aria-current={active ? 'page' : undefined}
              className={`-mb-px border-b-[3px] px-0.5 py-2.5 text-body font-semibold ${
                active ? 'border-ink text-ink' : 'border-transparent text-ink-muted hover:text-ink'
              }`}
            >
              {tab.label}
            </button>
          );
        })}
      </nav>

      <div className="ml-auto flex items-center gap-3 py-2.5">
        <span className="flex items-center gap-2 text-body" role="status">
          <span
            aria-hidden="true"
            className={`h-2.5 w-2.5 ${live ? 'bg-ink' : 'border-2 border-ink-muted'}`}
          />
          <span className={live ? 'text-ink' : 'text-ink-muted'}>
            {live ? 'Live feed connected' : 'Live feed offline, retrying'}
          </span>
        </span>
        <button type="button" className="btn" onClick={onOptimize} disabled={optimizing}>
          <Route className="h-4 w-4" aria-hidden="true" />
          {optimizing ? 'Re-optimising…' : 'Re-optimise routes'}
        </button>
        <button
          type="button"
          className="btn px-2"
          onClick={onRefresh}
          disabled={refreshing}
          aria-label="Refresh data"
          title="Refresh data"
        >
          <RefreshCw className={`h-4 w-4 ${refreshing ? 'animate-spin' : ''}`} aria-hidden="true" />
        </button>
      </div>
    </header>
  );
}
