import { ArrowUpRight, Camera, CheckCircle2, ShieldAlert } from 'lucide-react';
import { resolveMediaUrl } from '../api/client';
import type { CameraZone, Incident } from '../types';
import { formatZoneType } from '../utils/format';

interface CctvZonesViewProps {
  cameras: CameraZone[];
  incidents: Incident[];
  onInspectIncident: (eventId: string) => void;
}

export function CctvZonesView({ cameras, incidents, onInspectIncident }: CctvZonesViewProps) {
  return (
    <div className="mx-auto max-w-[1920px] p-4">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-bold text-slate-100">Bengaluru CCTV Camera Zones (8 Feeds)</h2>
          <p className="text-xs text-slate-400">
            Live status across BBMP municipal monitoring corridors. Clean zones are skipped by dynamic dispatch.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        {cameras.map((cam) => {
          const zoneIncidents = incidents.filter((i) => i.camera_id === cam.camera_id);
          const active = zoneIncidents.find((i) => i.cleanup_status !== 'resolved');
          const latest = active ?? zoneIncidents[0];
          const snapUrl =
            resolveMediaUrl(latest?.media_urls?.masked_keyframes?.post_throw) ??
            resolveMediaUrl(latest?.media_urls?.masked_keyframes?.mid_throw) ??
            (latest ? `/media/incidents/${latest.event_id}/masked_keyframes/post_throw.jpg` : null);

          return (
            <div
              key={cam.camera_id}
              className={`flex flex-col overflow-hidden rounded-2xl border bg-slate-900/90 ${
                active?.severity_tier === 'critical'
                  ? 'border-rose-500/50'
                  : active
                    ? 'border-amber-500/40'
                    : 'border-slate-800'
              }`}
            >
              <div className="flex items-center justify-between border-b border-slate-800 px-3.5 py-2.5">
                <div className="flex items-center gap-2">
                  <Camera className="h-4 w-4 text-cyan-400" />
                  <span className="font-mono text-xs font-bold text-slate-100">{cam.camera_id}</span>
                </div>
                {active ? (
                  <span
                    className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${
                      active.severity_tier === 'critical'
                        ? 'bg-rose-500/20 text-rose-300'
                        : 'bg-amber-500/20 text-amber-300'
                    }`}
                  >
                    <ShieldAlert className="h-3 w-3" />
                    {active.severity_tier} ({Math.round(active.severity_score)})
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-bold uppercase text-emerald-300">
                    <CheckCircle2 className="h-3 w-3" />
                    Clean Zone
                  </span>
                )}
              </div>

              <div className="relative h-36 bg-slate-950">
                {snapUrl && active ? (
                  <img
                    src={snapUrl}
                    alt={cam.name}
                    onError={(e) => {
                      (e.currentTarget as HTMLImageElement).style.display = 'none';
                    }}
                    className="h-full w-full object-cover"
                  />
                ) : (
                  <div className="flex h-full flex-col items-center justify-center text-xs text-slate-500">
                    <Camera className="mb-1 h-5 w-5 text-slate-700" />
                    {active ? 'Snapshot in Stage 2 buffer' : 'No active dumping detected'}
                  </div>
                )}
              </div>

              <div className="flex flex-1 flex-col justify-between p-3.5">
                <div>
                  <h3 className="text-sm font-bold text-slate-100">{cam.name}</h3>
                  <p className="mt-0.5 text-[11px] text-slate-400">
                    {formatZoneType(cam.zone_type)} · Env Risk {cam.default_env_risk} · Obstruction{' '}
                    {cam.default_obstruction}
                  </p>
                </div>

                {latest && (
                  <button
                    type="button"
                    onClick={() => onInspectIncident(latest.event_id)}
                    className="mt-3 inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-semibold text-cyan-300 transition hover:bg-slate-700"
                  >
                    Inspect {latest.event_id}
                    <ArrowUpRight className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
