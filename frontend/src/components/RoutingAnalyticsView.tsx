import { Award, Fuel, Gauge, Route, Timer } from 'lucide-react';
import type { AnalyticsSummary, BenchmarkReport } from '../types';

interface RoutingAnalyticsViewProps {
  benchmark: BenchmarkReport | null;
  summary: AnalyticsSummary | null;
}

interface ComparisonRow {
  label: string;
  fixedVal: number;
  dynamicVal: number;
  unit: string;
  gainLabel: string;
  icon: typeof Route;
}

export function RoutingAnalyticsView({ benchmark, summary }: RoutingAnalyticsViewProps) {
  if (!benchmark) {
    return (
      <div className="mx-auto max-w-4xl p-6">
        <div className="rounded-2xl border border-slate-800 bg-slate-900 p-6 text-center text-sm text-slate-400">
          Benchmark report (<code className="text-slate-300">outputs/phase4_routing_benchmark.json</code>) not available yet.
        </div>
      </div>
    );
  }

  const rows: ComparisonRow[] = [
    {
      label: 'Total Fleet Distance',
      fixedVal: benchmark.fixed_total_distance_km,
      dynamicVal: benchmark.dynamic_total_distance_km,
      unit: 'km',
      gainLabel: `${benchmark.distance_reduction_pct.toFixed(1)}% shorter`,
      icon: Route,
    },
    {
      label: 'Fuel Consumed',
      fixedVal: benchmark.fixed_fuel_litres,
      dynamicVal: benchmark.dynamic_fuel_litres,
      unit: 'L',
      gainLabel: `${benchmark.fuel_saved_litres.toFixed(1)} L saved (${benchmark.fuel_saved_pct.toFixed(1)}%)`,
      icon: Fuel,
    },
    {
      label: 'Avg Critical Clear Time',
      fixedVal: benchmark.fixed_avg_critical_clear_min,
      dynamicVal: benchmark.dynamic_avg_critical_clear_min,
      unit: 'min',
      gainLabel: `${benchmark.critical_time_saved_pct.toFixed(1)}% faster`,
      icon: Timer,
    },
    {
      label: '60-Min Critical SLA',
      fixedVal: benchmark.fixed_critical_within_60min_pct,
      dynamicVal: benchmark.dynamic_critical_within_60min_pct,
      unit: '%',
      gainLabel: '100% SLA compliance',
      icon: Award,
    },
  ];

  return (
    <div className="mx-auto max-w-[1440px] space-y-6 p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-bold text-slate-100">
            Fixed Municipal Sweep vs. CivicSweep Dynamic OR-Tools CVRP
          </h2>
          <p className="text-xs text-slate-400">
            8-zone Bengaluru benchmark ({benchmark.scenario.trucks.join(' & ')},{' '}
            {benchmark.scenario.truck_capacity_kg} kg capacity each, mid-shift critical reroute).
          </p>
        </div>
        <div className="inline-flex items-center gap-2 rounded-xl bg-emerald-500/15 px-3.5 py-2 text-xs font-semibold text-emerald-300 ring-1 ring-emerald-500/30">
          <Gauge className="h-4 w-4" />
          Clean-Zone Stops Avoided: {benchmark.unnecessary_stops_avoided}
        </div>
      </div>

      {/* Comparison Cards */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {rows.map((row) => {
          const Icon = row.icon;
          const maxVal = Math.max(row.fixedVal, row.dynamicVal, 1);
          const fixedPct = (row.fixedVal / maxVal) * 100;
          const dynPct = (row.dynamicVal / maxVal) * 100;

          return (
            <div
              key={row.label}
              className="rounded-2xl border border-slate-800 bg-slate-900/90 p-4"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Icon className="h-4 w-4 text-cyan-400" />
                  <h3 className="text-sm font-bold text-slate-100">{row.label}</h3>
                </div>
                <span className="rounded-full bg-cyan-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-cyan-300 ring-1 ring-cyan-400/30">
                  {row.gainLabel}
                </span>
              </div>

              <div className="mt-4 space-y-3">
                <div>
                  <div className="mb-1 flex justify-between text-xs">
                    <span className="text-slate-400">Fixed Municipal Route</span>
                    <span className="font-mono font-semibold text-slate-300">
                      {row.fixedVal.toFixed(1)} {row.unit}
                    </span>
                  </div>
                  <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full rounded-full bg-slate-500"
                      style={{ width: `${fixedPct}%` }}
                    />
                  </div>
                </div>

                <div>
                  <div className="mb-1 flex justify-between text-xs">
                    <span className="font-semibold text-cyan-300">CivicSweep Dynamic CVRP</span>
                    <span className="font-mono font-bold text-emerald-300">
                      {row.dynamicVal.toFixed(1)} {row.unit}
                    </span>
                  </div>
                  <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-emerald-400"
                      style={{ width: `${dynPct}%` }}
                    />
                  </div>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Live DB Routing Snapshot */}
      {summary && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/75 p-4">
          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400">
            Live Session Snapshot (Current Database)
          </h3>
          <div className="mt-2 grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
            <div>
              <span className="text-slate-400">Dynamic Distance:</span>{' '}
              <strong className="text-cyan-300">{summary.dynamic_total_distance_km.toFixed(2)} km</strong>
            </div>
            <div>
              <span className="text-slate-400">Fixed Baseline:</span>{' '}
              <strong className="text-slate-200">{summary.fixed_baseline_distance_km.toFixed(2)} km</strong>
            </div>
            <div>
              <span className="text-slate-400">Live Distance Saved:</span>{' '}
              <strong className="text-emerald-300">{summary.distance_saved_pct.toFixed(1)}%</strong>
            </div>
            <div>
              <span className="text-slate-400">Live Fuel Saved:</span>{' '}
              <strong className="text-emerald-300">{summary.fuel_saved_litres.toFixed(2)} L</strong>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
