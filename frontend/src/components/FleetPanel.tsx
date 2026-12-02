import { Clock, MapPin, Truck } from 'lucide-react';
import type { FleetRoutes } from '../types';

interface FleetPanelProps {
  fleetRoutes: FleetRoutes | null;
  onSelectIncident: (eventId: string) => void;
}

export function FleetPanel({ fleetRoutes, onSelectIncident }: FleetPanelProps) {
  const routes = fleetRoutes?.routes ?? [];

  if (routes.length === 0) {
    return (
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 text-xs text-slate-400">
        No active fleet routes yet. Ingest an incident or click{' '}
        <span className="font-semibold text-cyan-300">Re-Optimize Fleet</span>.
      </div>
    );
  }

  return (
    <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
      {routes.map((route) => {
        const isTruck1 = route.truck_id === 'TRUCK-01';
        const accentText = isTruck1 ? 'text-cyan-300' : 'text-emerald-300';
        const accentBar = isTruck1 ? 'bg-cyan-400' : 'bg-emerald-400';
        const badgeBg = isTruck1
          ? 'bg-cyan-500/20 text-cyan-200 ring-cyan-400/40'
          : 'bg-emerald-500/20 text-emerald-200 ring-emerald-400/40';

        return (
          <div
            key={route.truck_id}
            className="rounded-2xl border border-slate-800 bg-slate-900/85 p-3.5"
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Truck className={`h-4 w-4 ${accentText}`} />
                <div>
                  <h3 className="text-sm font-bold text-slate-100">{route.truck_id}</h3>
                  <p className="text-[11px] text-slate-400">{route.truck_name}</p>
                </div>
              </div>
              <div className="text-right text-xs">
                <div className="font-semibold text-slate-200">
                  {route.distance_km.toFixed(1)} km · {route.duration_min.toFixed(0)} min
                </div>
                <div className={`text-[11px] font-semibold ${accentText}`}>
                  {route.utilization_pct.toFixed(1)}% utilization
                </div>
              </div>
            </div>

            {/* Capacity bar */}
            <div className="mt-2.5">
              <div className="mb-1 flex justify-between text-[11px] text-slate-400">
                <span>Payload Capacity</span>
                <span className="font-medium text-slate-200">
                  {route.load_kg.toFixed(0)} / 2500 kg
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className={`h-full rounded-full transition-all ${accentBar}`}
                  style={{ width: `${Math.min(100, route.utilization_pct)}%` }}
                />
              </div>
            </div>

            {/* Stops */}
            <div className="mt-3 space-y-1.5">
              {route.stops.length === 0 ? (
                <p className="text-[11px] italic text-slate-500">Idle at BBMP Central Yard</p>
              ) : (
                route.stops.map((stop, idx) => (
                  <button
                    key={stop.incident_id}
                    type="button"
                    onClick={() => onSelectIncident(stop.incident_id)}
                    className="flex w-full items-center justify-between gap-2 rounded-lg bg-slate-950/70 px-2.5 py-1.5 text-left text-xs ring-1 ring-slate-800 transition hover:ring-slate-600"
                  >
                    <div className="flex min-w-0 items-center gap-2">
                      <span
                        className={`flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-[11px] font-bold ring-1 ${badgeBg}`}
                      >
                        {idx + 1}
                      </span>
                      <div className="min-w-0">
                        <div className="truncate font-medium text-slate-200">
                          {stop.location_name}
                        </div>
                        <div className="flex items-center gap-1.5 text-[10px] text-slate-400">
                          <MapPin className="h-2.5 w-2.5" />
                          <span>{stop.camera_id}</span>
                          <span>·</span>
                          <span
                            className={
                              stop.severity_tier === 'critical'
                                ? 'font-semibold text-rose-300'
                                : stop.severity_tier === 'medium'
                                  ? 'font-semibold text-amber-300'
                                  : 'text-blue-300'
                            }
                          >
                            {stop.severity_tier.toUpperCase()} ({stop.severity_score.toFixed(0)})
                          </span>
                        </div>
                      </div>
                    </div>
                    <span className="inline-flex shrink-0 items-center gap-1 text-[11px] font-medium text-slate-300">
                      <Clock className="h-3 w-3 text-slate-500" />
                      {stop.eta_min.toFixed(0)}m
                    </span>
                  </button>
                ))
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}
