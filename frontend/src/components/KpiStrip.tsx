import type { ReactNode } from 'react';
import type { AnalyticsSummary, BenchmarkReport } from '../types';

interface KpiStripProps {
  summary: AnalyticsSummary | null;
  benchmark: BenchmarkReport | null;
  live: boolean;
  lastUpdated: Date | null;
}

function Figure({ label, value, emphasis }: { label: string; value: ReactNode; emphasis?: 'critical' }) {
  return (
    <div className="flex shrink-0 flex-col justify-center border-l border-rule px-4 first:border-l-0 first:pl-0">
      <span className={`text-figure font-semibold ${emphasis === 'critical' ? 'text-critical' : 'text-ink'}`}>
        {value}
      </span>
      <span className="text-meta text-ink-muted">{label}</span>
    </div>
  );
}

const dash = '–';
const time = (d: Date) => d.toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', hour12: false });

/**
 * Two clearly separated groups: what is true this shift (live API) and what the
 * offline benchmark simulation showed. They never share a label.
 */
export function KpiStrip({ summary, benchmark, live, lastUpdated }: KpiStripProps) {
  const s = summary;
  const critical = s?.critical_incidents ?? 0;

  return (
    <section
      aria-label="Key figures"
      className="flex items-stretch gap-6 overflow-x-auto border-b border-rule bg-paper px-4 py-2"
    >
      <div className="flex shrink-0 items-stretch gap-3">
        <h2 className="flex w-[84px] shrink-0 flex-col justify-center text-meta leading-tight">
          <span className="font-semibold text-ink">Live this shift</span>
          <span className="text-ink-muted">
            {live ? 'updates live' : lastUpdated ? `as of ${time(lastUpdated)}` : 'no data yet'}
          </span>
        </h2>
        <div className="flex items-stretch">
          <Figure label="Open cases" value={s ? s.active_incidents : dash} />
          <Figure
            label="Critical open"
            value={s ? critical : dash}
            emphasis={critical > 0 ? 'critical' : undefined}
          />
          <Figure label="Awaiting review" value={s ? s.verification_queue : dash} />
          <Figure label="Cleared" value={s ? s.resolved_incidents : dash} />
          <Figure
            label="Distance saved vs fixed"
            value={s ? `${s.distance_saved_pct.toFixed(0)}%` : dash}
          />
          <Figure label="Fuel saved" value={s ? `${s.fuel_saved_litres.toFixed(1)} L` : dash} />
        </div>
      </div>

      <div className="flex shrink-0 items-stretch gap-3 border-l-2 border-ink pl-4">
        <h2 className="flex w-[96px] shrink-0 flex-col justify-center text-meta leading-tight">
          <span className="font-semibold text-ink">Benchmark</span>
          <span className="text-ink-muted">{benchmark ? '8-zone simulation, not live' : 'Not run yet. See Routing analytics.'}</span>
        </h2>
        <div className="flex items-stretch">
          <Figure
            label="Faster critical clear time"
            value={benchmark ? `${benchmark.critical_time_saved_pct.toFixed(0)}%` : dash}
          />
          <Figure
            label={
              benchmark
                ? `Critical cleared within 60 min (fixed: ${benchmark.fixed_critical_within_60min_pct.toFixed(0)}%)`
                : 'Critical cleared within 60 min'
            }
            value={benchmark ? `${benchmark.dynamic_critical_within_60min_pct.toFixed(0)}%` : dash}
          />
        </div>
      </div>
    </section>
  );
}
