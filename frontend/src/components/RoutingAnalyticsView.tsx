import type { AnalyticsSummary, BenchmarkReport } from '../types';
import { StateMessage } from './ui/primitives';

interface RoutingAnalyticsViewProps {
  benchmark: BenchmarkReport | null;
  summary: AnalyticsSummary | null;
  loading: boolean;
}

interface Metric {
  label: string;
  unit: string;
  better: 'lower' | 'higher';
  fixed: number;
  dynamic: number;
  digits: number;
}

function niceMax(v: number): number {
  if (v <= 0) return 1;
  const exp = 10 ** Math.floor(Math.log10(v));
  const n = v / exp;
  const step = [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((s) => n <= s) ?? 10;
  return Math.round(step * exp * 100) / 100;
}

function delta(m: Metric): string {
  if (m.unit === '%') {
    const pts = m.dynamic - m.fixed;
    return `${pts >= 0 ? '+' : '−'}${Math.abs(pts).toFixed(0)} pts`;
  }
  if (m.fixed === 0) return '';
  const pct = ((m.dynamic - m.fixed) / m.fixed) * 100;
  return `${pct >= 0 ? '+' : '−'}${Math.abs(pct).toFixed(0)}%`;
}

const fmt = (v: number, d: number) => v.toLocaleString('en-IN', { minimumFractionDigits: d, maximumFractionDigits: d });

/** Fixed sweep vs dynamic dispatch as one dumbbell per measure, each on its own zero-based axis. */
function Dumbbell({ m }: { m: Metric }) {
  const max = m.unit === '%' ? 100 : niceMax(Math.max(m.fixed, m.dynamic) * 1.08);
  const fx = (m.fixed / max) * 100;
  const dx = (m.dynamic / max) * 100;
  const lo = Math.min(fx, dx);
  const unit = m.unit === '%' ? '%' : ` ${m.unit}`;
  // Keep the two value labels from colliding when the dots are close.
  const close = Math.abs(fx - dx) < 12;

  return (
    <div className="grid grid-cols-1 items-center gap-x-6 gap-y-1 border-b border-rule py-5 last:border-b-0 md:grid-cols-[minmax(200px,260px)_minmax(0,1fr)_120px]">
      <div>
        <div className="font-semibold text-ink">{m.label}</div>
        <div className="text-meta text-ink-muted">
          {m.unit === '%' ? 'percent' : m.unit}, {m.better} is better
        </div>
      </div>

      <div className="relative h-[64px]" role="img" aria-label={`${m.label}: fixed route ${fmt(m.fixed, m.digits)}${unit}, dynamic dispatch ${fmt(m.dynamic, m.digits)}${unit}`}>
        {/* axis */}
        <div aria-hidden="true" className="absolute inset-x-0 top-[30px] h-px bg-rule" />
        <div aria-hidden="true" className="absolute left-0 top-[26px] h-[9px] w-px bg-rule" />
        <div aria-hidden="true" className="absolute right-0 top-[26px] h-[9px] w-px bg-rule" />
        <span aria-hidden="true" className="absolute left-0 top-[42px] text-meta text-ink-muted">0</span>
        <span aria-hidden="true" className="absolute right-0 top-[42px] text-meta text-ink-muted">
          {fmt(max, 0)}
        </span>
        {/* gap between the two */}
        <div
          aria-hidden="true"
          className="absolute top-[29px] h-[3px] bg-ink"
          style={{ left: `${lo}%`, width: `${Math.abs(fx - dx)}%` }}
        />
        {/* fixed: hollow steel */}
        <span
          title={`Fixed route: ${fmt(m.fixed, m.digits)}${unit}`}
          className="absolute top-[24px] h-[14px] w-[14px] -translate-x-1/2 rounded-full border-[2.5px] border-steel bg-surface"
          style={{ left: `${fx}%` }}
        />
        {/* dynamic: filled ink with a surface ring */}
        <span
          title={`Dynamic dispatch: ${fmt(m.dynamic, m.digits)}${unit}`}
          className="absolute top-[24px] h-[14px] w-[14px] -translate-x-1/2 rounded-full bg-ink shadow-[0_0_0_2px_var(--color-surface)]"
          style={{ left: `${dx}%` }}
        />
        {/* value labels: dynamic above, fixed above too unless they'd collide, then below */}
        <span
          aria-hidden="true"
          className="absolute top-0 -translate-x-1/2 whitespace-nowrap font-semibold text-ink"
          style={{ left: `${dx}%` }}
        >
          {fmt(m.dynamic, m.digits)}
        </span>
        <span
          aria-hidden="true"
          className={`absolute -translate-x-1/2 whitespace-nowrap text-ink-muted ${close ? 'top-[42px]' : 'top-0'}`}
          style={{ left: `${fx}%` }}
        >
          {fmt(m.fixed, m.digits)}
        </span>
      </div>

      <div className="whitespace-nowrap text-figure font-semibold text-ink md:text-right">{delta(m)}</div>
    </div>
  );
}

export function RoutingAnalyticsView({ benchmark, summary, loading }: RoutingAnalyticsViewProps) {
  const generated = benchmark
    ? new Date(benchmark.generated_at).toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric' })
    : '';

  const metrics: Metric[] = benchmark
    ? [
        {
          label: 'Fleet distance',
          unit: 'km',
          better: 'lower',
          fixed: benchmark.fixed_total_distance_km,
          dynamic: benchmark.dynamic_total_distance_km,
          digits: 1,
        },
        {
          label: 'Fuel used',
          unit: 'L',
          better: 'lower',
          fixed: benchmark.fixed_fuel_litres,
          dynamic: benchmark.dynamic_fuel_litres,
          digits: 1,
        },
        {
          label: 'Average time to clear a critical case',
          unit: 'min',
          better: 'lower',
          fixed: benchmark.fixed_avg_critical_clear_min,
          dynamic: benchmark.dynamic_avg_critical_clear_min,
          digits: 1,
        },
        {
          label: 'Critical cases cleared within 60 min',
          unit: '%',
          better: 'higher',
          fixed: benchmark.fixed_critical_within_60min_pct,
          dynamic: benchmark.dynamic_critical_within_60min_pct,
          digits: 0,
        },
      ]
    : [];

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-[1200px] px-4 py-5">
        <div className="mb-4 max-w-[72ch]">
          <h2 className="text-title font-bold">Fixed sweep vs dynamic dispatch</h2>
          {benchmark && (
            <p className="text-ink-muted">
              Benchmark from an {benchmark.scenario.zones}-zone Bengaluru simulation: {benchmark.scenario.trucks.length}{' '}
              trucks with {fmt(benchmark.scenario.truck_capacity_kg, 0)} kg each, and one critical case added mid-shift.
              Run on {generated}. These are simulation results, not live data.
            </p>
          )}
        </div>

        {loading && !benchmark ? (
          <StateMessage title="Loading the routing benchmark." />
        ) : !benchmark ? (
          <StateMessage
            title="Benchmark not run yet."
            detail={
              <>
                Run <code className="font-semibold">python -m backend.benchmark_routing</code> to generate{' '}
                <code>outputs/phase4_routing_benchmark.json</code>, then refresh.
              </>
            }
          />
        ) : (
          <section aria-label="Benchmark comparison" className="rounded-case border border-rule bg-surface px-5">
            <div className="flex flex-wrap items-center gap-x-6 gap-y-1 border-b border-rule py-3 text-body">
              <span className="flex items-center gap-2">
                <span aria-hidden="true" className="h-[14px] w-[14px] rounded-full border-[2.5px] border-steel bg-surface" />
                Fixed route: every zone, every shift
              </span>
              <span className="flex items-center gap-2">
                <span aria-hidden="true" className="h-[14px] w-[14px] rounded-full bg-ink" />
                Dynamic dispatch: only zones with open cases, critical first
              </span>
              <span className="text-ink-muted md:ml-auto">Change from fixed</span>
            </div>
            {metrics.map((m) => (
              <Dumbbell key={m.label} m={m} />
            ))}
            <p className="border-t border-rule py-3 text-ink">
              <span className="font-semibold">{benchmark.unnecessary_stops_avoided} clean-zone stops skipped</span>
              <span className="text-ink-muted">
                {benchmark.scenario.clean_zones_skipped.length > 0 &&
                  ` (${benchmark.scenario.clean_zones_skipped.join(', ')})`}
                . A fixed sweep visits them anyway.
              </span>
            </p>
            <details className="border-t border-rule py-3">
              <summary className="cursor-pointer font-medium text-ink">Show the numbers as a table</summary>
              <table className="mt-2 w-full max-w-[640px] text-body">
                <thead>
                  <tr className="border-b border-rule text-left text-meta text-ink-muted">
                    <th scope="col" className="py-1.5 pr-3 font-medium">Measure</th>
                    <th scope="col" className="py-1.5 pr-3 text-right font-medium">Fixed</th>
                    <th scope="col" className="py-1.5 pr-3 text-right font-medium">Dynamic</th>
                    <th scope="col" className="py-1.5 text-right font-medium">Change</th>
                  </tr>
                </thead>
                <tbody>
                  {metrics.map((m) => (
                    <tr key={m.label} className="border-b border-rule last:border-b-0">
                      <th scope="row" className="py-1.5 pr-3 text-left font-normal">
                        {m.label} ({m.unit})
                      </th>
                      <td className="py-1.5 pr-3 text-right">{fmt(m.fixed, m.digits)}</td>
                      <td className="py-1.5 pr-3 text-right font-semibold">{fmt(m.dynamic, m.digits)}</td>
                      <td className="py-1.5 text-right">{delta(m)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>
          </section>
        )}

        <section aria-label="This shift" className="mt-6">
          <h3 className="text-section font-semibold">This shift, live</h3>
          <p className="mb-2 text-meta text-ink-muted">
            Today's open cases routed both ways, recalculated after every change.
          </p>
          {summary ? (
            <dl className="flex flex-wrap border-y border-rule">
              {[
                ['Dynamic route', `${fmt(summary.dynamic_total_distance_km, 1)} km`],
                ['Fixed route for the same cases', `${fmt(summary.fixed_baseline_distance_km, 1)} km`],
                ['Distance saved', `${fmt(summary.distance_saved_pct, 0)}%`],
                ['Fuel saved', `${fmt(summary.fuel_saved_litres, 1)} L`],
              ].map(([k, v]) => (
                <div key={k} className="border-l border-rule px-4 py-2.5 first:border-l-0 first:pl-0">
                  <dt className="text-meta text-ink-muted">{k}</dt>
                  <dd className="m-0 text-figure font-semibold">{v}</dd>
                </div>
              ))}
            </dl>
          ) : (
            <StateMessage title="No live figures yet." detail="They appear once the server responds." />
          )}
        </section>
      </div>
    </div>
  );
}
