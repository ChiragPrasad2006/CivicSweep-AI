import {
  Activity,
  AlertTriangle,
  BarChart3,
  Camera,
  CheckCircle2,
  Map as MapIcon,
  RefreshCw,
  Route,
  ShieldAlert,
  Truck,
} from 'lucide-react';
import type { WsConnectionState } from '../hooks/useLiveSocket';
import type { AnalyticsSummary, BenchmarkReport, DashboardTab } from '../types';

interface CommandHeaderProps {
  activeTab: DashboardTab;
  onTabChange: (tab: DashboardTab) => void;
  wsStatus: WsConnectionState;
  summary: AnalyticsSummary | null;
  benchmark: BenchmarkReport | null;
  optimizing: boolean;
  refreshing: boolean;
  onOptimize: () => void;
  onRefresh: () => void;
}

export function CommandHeader({
  activeTab,
  onTabChange,
  wsStatus,
  summary,
  benchmark,
  optimizing,
  refreshing,
  onOptimize,
  onRefresh,
}: CommandHeaderProps) {
  const tabs: { id: DashboardTab; label: string; icon: typeof MapIcon }[] = [
    { id: 'map', label: 'Command Map', icon: MapIcon },
    { id: 'zones', label: 'CCTV Zones', icon: Camera },
    { id: 'analytics', label: 'Routing Analytics', icon: BarChart3 },
  ];

  return (
    <header className="border-b border-slate-800/90 bg-slate-950/95 backdrop-blur-md">
      <div className="mx-auto flex max-w-[1920px] flex-wrap items-center justify-between gap-3 px-4 py-3">
        {/* Branding */}
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-500/20 to-emerald-500/20 ring-1 ring-cyan-400/40">
            <Truck className="h-5 w-5 text-cyan-300" />
          </div>
          <div>
            <div className="flex items-center gap-2.5">
              <h1 className="text-lg font-bold tracking-tight text-slate-50">CivicSweep AI</h1>
              <span className="rounded-md bg-slate-800 px-2 py-0.5 text-[11px] font-medium text-cyan-300 ring-1 ring-slate-700">
                Bengaluru / BBMP
              </span>
              <span
                className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-semibold tracking-wide ring-1 ${
                  wsStatus === 'live'
                    ? 'bg-emerald-500/15 text-emerald-300 ring-emerald-500/40'
                    : 'bg-amber-500/15 text-amber-300 ring-amber-500/40'
                }`}
              >
                <span
                  className={`h-2 w-2 rounded-full ${
                    wsStatus === 'live'
                      ? 'animate-pulse bg-emerald-400'
                      : 'animate-ping bg-amber-400'
                  }`}
                />
                {wsStatus === 'live' ? 'LIVE' : 'RECONNECTING'}
              </span>
            </div>
            <p className="text-xs text-slate-400">
              Municipal Waste Intelligence &amp; Dynamic Fleet Dispatch
            </p>
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav className="flex items-center gap-1 rounded-xl bg-slate-900/90 p-1 ring-1 ring-slate-800">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => onTabChange(tab.id)}
                className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  active
                    ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-400/40'
                    : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {tab.label}
              </button>
            );
          })}
        </nav>

        {/* Actions */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onOptimize}
            disabled={optimizing}
            className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-500/20 px-3 py-1.5 text-xs font-semibold text-cyan-200 ring-1 ring-cyan-400/40 transition hover:bg-cyan-500/30 disabled:opacity-50"
          >
            <Route className={`h-3.5 w-3.5 ${optimizing ? 'animate-spin' : ''}`} />
            {optimizing ? 'Optimizing…' : 'Re-Optimize Fleet'}
          </button>
          <button
            type="button"
            onClick={onRefresh}
            disabled={refreshing}
            className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-semibold text-slate-200 ring-1 ring-slate-700 transition hover:bg-slate-700 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? 'animate-spin' : ''}`} />
            Refresh Data
          </button>
        </div>
      </div>

      {/* Compact KPI Strip */}
      <div className="mx-auto grid max-w-[1920px] grid-cols-2 gap-2.5 border-t border-slate-800/70 px-4 py-2.5 lg:grid-cols-4">
        {/* Active Incidents */}
        <div className="flex items-center justify-between rounded-xl bg-slate-900/80 px-3.5 py-2.5 ring-1 ring-slate-800">
          <div>
            <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
              Active Incidents
            </p>
            <div className="mt-0.5 flex items-baseline gap-2">
              <span className="text-2xl font-bold text-slate-50">
                {summary ? summary.active_incidents : '—'}
              </span>
              {summary && summary.critical_incidents > 0 && (
                <span className="inline-flex items-center gap-1 rounded-full bg-rose-500/20 px-2 py-0.5 text-[11px] font-semibold text-rose-300 ring-1 ring-rose-500/40">
                  <AlertTriangle className="h-3 w-3" />
                  {summary.critical_incidents} Critical
                </span>
              )}
            </div>
          </div>
          <Activity className="h-6 w-6 text-rose-400/70" />
        </div>

        {/* Awaiting Verification */}
        <div className="flex items-center justify-between rounded-xl bg-slate-900/80 px-3.5 py-2.5 ring-1 ring-slate-800">
          <div>
            <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
              Awaiting Verification
            </p>
            <div className="mt-0.5 flex items-baseline gap-2">
              <span className="text-2xl font-bold text-amber-300">
                {summary ? summary.verification_queue : '—'}
              </span>
              <span className="text-xs text-slate-400">enforcement queue</span>
            </div>
          </div>
          <ShieldAlert className="h-6 w-6 text-amber-400/70" />
        </div>

        {/* Resolved Today */}
        <div className="flex items-center justify-between rounded-xl bg-slate-900/80 px-3.5 py-2.5 ring-1 ring-slate-800">
          <div>
            <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
              Resolved Today
            </p>
            <div className="mt-0.5 flex items-baseline gap-2">
              <span className="text-2xl font-bold text-emerald-300">
                {summary ? summary.resolved_incidents : '—'}
              </span>
              <span className="text-xs text-slate-400">verified cleanups</span>
            </div>
          </div>
          <CheckCircle2 className="h-6 w-6 text-emerald-400/70" />
        </div>

        {/* Fleet Efficiency */}
        <div className="flex items-center justify-between rounded-xl bg-slate-900/80 px-3.5 py-2.5 ring-1 ring-slate-800">
          <div className="min-w-0">
            <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
              Fleet Efficiency
            </p>
            <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-0.5 text-xs">
              <span className="font-semibold text-cyan-300">
                {summary ? `${summary.distance_saved_pct.toFixed(1)}%` : '—'} dist saved
              </span>
              <span className="font-semibold text-emerald-300">
                {summary ? `${summary.fuel_saved_litres.toFixed(1)} L` : '—'} fuel
              </span>
              <span className="font-semibold text-violet-300">
                {benchmark ? `${benchmark.critical_time_saved_pct.toFixed(1)}%` : '—'} crit gain
              </span>
            </div>
          </div>
          <Truck className="h-6 w-6 shrink-0 text-cyan-400/70" />
        </div>
      </div>
    </header>
  );
}
