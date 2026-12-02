import { AlertCircle, CheckCircle2, Clock, ShieldCheck } from 'lucide-react';
import type { CameraZone, Incident, IncidentFilter } from '../types';
import { filterIncidents, formatPlateDisplay, formatTimeAgo } from '../utils/format';

interface IncidentQueueProps {
  incidents: Incident[];
  cameras: CameraZone[];
  filter: IncidentFilter;
  onFilterChange: (filter: IncidentFilter) => void;
  selectedIncidentId: string | null;
  onSelectIncident: (eventId: string) => void;
}

const FILTERS: { id: IncidentFilter; label: string }[] = [
  { id: 'all', label: 'All' },
  { id: 'awaiting_verification', label: 'Awaiting Verification' },
  { id: 'critical', label: 'Critical' },
  { id: 'resolved', label: 'Resolved' },
];

export function IncidentQueue({
  incidents,
  cameras,
  filter,
  onFilterChange,
  selectedIncidentId,
  onSelectIncident,
}: IncidentQueueProps) {
  const cameraMap = new Map(cameras.map((c) => [c.camera_id, c]));
  const filtered = filterIncidents(incidents, filter);

  return (
    <div className="flex h-full flex-col rounded-2xl border border-slate-800 bg-slate-900/85">
      <div className="border-b border-slate-800 p-3.5">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-bold text-slate-100">Incident Queue</h2>
          <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[11px] font-semibold text-slate-300">
            {filtered.length} shown
          </span>
        </div>
        <div className="mt-2.5 flex flex-wrap gap-1.5">
          {FILTERS.map((f) => {
            const active = filter === f.id;
            return (
              <button
                key={f.id}
                type="button"
                onClick={() => onFilterChange(f.id)}
                className={`rounded-lg px-2.5 py-1 text-[11px] font-semibold transition ${
                  active
                    ? 'bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-400/40'
                    : 'bg-slate-800/80 text-slate-400 hover:bg-slate-800 hover:text-slate-200'
                }`}
              >
                {f.label}
              </button>
            );
          })}
        </div>
      </div>

      <div className="flex-1 space-y-2 overflow-y-auto p-3">
        {filtered.length === 0 ? (
          <div className="flex h-36 flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 text-center text-xs text-slate-500">
            <AlertCircle className="mb-1.5 h-5 w-5 text-slate-600" />
            No incidents match this filter.
          </div>
        ) : (
          filtered.map((inc) => {
            const cam = cameraMap.get(inc.camera_id);
            const selected = inc.event_id === selectedIncidentId;
            const isResolved = inc.cleanup_status === 'resolved';
            const tierColor = isResolved
              ? 'bg-emerald-500/15 text-emerald-300 ring-emerald-500/30'
              : inc.severity_tier === 'critical'
                ? 'bg-rose-500/20 text-rose-300 ring-rose-500/40'
                : inc.severity_tier === 'medium'
                  ? 'bg-amber-500/20 text-amber-300 ring-amber-500/40'
                  : 'bg-blue-500/20 text-blue-300 ring-blue-500/40';

            return (
              <button
                key={inc.event_id}
                type="button"
                onClick={() => onSelectIncident(inc.event_id)}
                className={`w-full rounded-xl p-3 text-left transition ${
                  selected
                    ? 'bg-slate-800/95 ring-2 ring-cyan-400/70'
                    : 'bg-slate-950/70 ring-1 ring-slate-800 hover:bg-slate-800/60 hover:ring-slate-700'
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="truncate text-xs font-bold text-slate-100">
                      {cam?.name ?? inc.camera_id}
                    </div>
                    <div className="mt-0.5 flex items-center gap-1.5 text-[11px] text-slate-400">
                      <span className="font-mono text-[10px] text-slate-300">{inc.event_id}</span>
                      <span>·</span>
                      <span className="inline-flex items-center gap-0.5">
                        <Clock className="h-2.5 w-2.5" />
                        {formatTimeAgo(inc.detected_at)}
                      </span>
                    </div>
                  </div>
                  <span className={`shrink-0 rounded-md px-2 py-0.5 text-[11px] font-bold ring-1 ${tierColor}`}>
                    {Math.round(inc.severity_score)}/100
                  </span>
                </div>

                <div className="mt-2 flex flex-wrap items-center justify-between gap-1.5 text-[11px]">
                  <span className="rounded bg-slate-800 px-2 py-0.5 font-mono font-semibold text-slate-200">
                    {formatPlateDisplay(inc)}
                  </span>
                  <div className="flex items-center gap-1">
                    {inc.verification_status === 'verified' && (
                      <span className="inline-flex items-center gap-1 rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-300">
                        <ShieldCheck className="h-3 w-3" /> Verified
                      </span>
                    )}
                    {inc.verification_status === 'awaiting_verification' && (
                      <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-amber-300">
                        Needs Review
                      </span>
                    )}
                    {inc.verification_status === 'rejected' && (
                      <span className="rounded bg-slate-700 px-1.5 py-0.5 text-[10px] font-semibold text-slate-300">
                        Plate Rejected
                      </span>
                    )}
                    {isResolved && (
                      <span className="inline-flex items-center gap-1 rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-200">
                        <CheckCircle2 className="h-3 w-3" /> Cleaned
                      </span>
                    )}
                  </div>
                </div>
              </button>
            );
          })
        )}
      </div>
    </div>
  );
}
