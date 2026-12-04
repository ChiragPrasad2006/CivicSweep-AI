import type { FleetRoutes } from '../types';
import { truckLabel, truckStyle } from './BengaluruMap';
import { SEVERITY_BORDER } from './ui/primitives';

interface FleetStripProps {
  fleetRoutes: FleetRoutes | null;
  onSelectIncident: (eventId: string) => void;
}

/** One dense row per truck: line sample, totals, then its stops in order. */
export function FleetStrip({ fleetRoutes, onSelectIncident }: FleetStripProps) {
  const routes = fleetRoutes?.routes ?? [];

  return (
    <section aria-label="Truck routes" className="border-t border-rule bg-surface">
      {routes.length === 0 ? (
        <p className="px-4 py-3 text-ink-muted">
          <span className="font-semibold text-ink">No trucks dispatched.</span> Approve a case or re-optimise routes to
          plan stops.
        </p>
      ) : (
        <table className="w-full text-body">
          <caption className="sr-only">Truck routes and stops</caption>
          <tbody>
            {routes.map((r, idx) => {
              const s = truckStyle(r.truck_id, idx);
              return (
                <tr key={r.truck_id} className="border-b border-rule last:border-b-0 align-top">
                  <th scope="row" className="w-[1%] whitespace-nowrap py-2 pl-4 pr-4 text-left font-normal">
                    <span className="flex items-center gap-2 font-semibold">
                      <svg width="22" height="6" aria-hidden="true">
                        <line x1="0" y1="3" x2="22" y2="3" stroke={s.color} strokeWidth="3" strokeDasharray={s.dashArray} />
                      </svg>
                      {truckLabel(r.truck_id)}
                    </span>
                    <span className="block text-meta text-ink-muted">
                      {r.distance_km.toFixed(1)} km, {Math.round(r.duration_min)} min, {Math.round(r.utilization_pct)}% full
                    </span>
                  </th>
                  <td className="py-2 pr-4">
                    {r.stops.length === 0 ? (
                      <span className="text-ink-muted">Idle at the depot</span>
                    ) : (
                      <ol className="flex flex-wrap gap-x-1 gap-y-1">
                        {r.stops.map((stop, i) => (
                          <li key={stop.incident_id}>
                            <button
                              type="button"
                              onClick={() => onSelectIncident(stop.incident_id)}
                              className={`flex items-baseline gap-1.5 rounded-case border border-rule border-l-4 px-2 py-0.5 hover:border-ink-muted ${
                                SEVERITY_BORDER[stop.severity_tier]
                              }`}
                            >
                              <span className="font-bold">{i + 1}</span>
                              <span className="max-w-[160px] truncate">{stop.location_name}</span>
                              <span className="text-meta text-ink-muted">{Math.round(stop.eta_min)} min</span>
                            </button>
                          </li>
                        ))}
                      </ol>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
    </section>
  );
}
