import { useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  EyeOff,
  FileWarning,
  Film,
  Scale,
  ShieldAlert,
  ShieldCheck,
  X,
  XCircle,
} from 'lucide-react';
import { resolveMediaUrl } from '../api/client';
import type { CameraZone, Incident, ResolvePayload, VerifyPayload } from '../types';

interface IncidentInspectorProps {
  incident: Incident;
  camera?: CameraZone;
  onClose: () => void;
  onVerify: (eventId: string, payload: VerifyPayload) => Promise<void>;
  onResolve: (eventId: string, payload: ResolvePayload) => Promise<void>;
}

const KEYFRAME_ORDER = ['pre_throw', 'mid_throw', 'post_throw'] as const;

export function IncidentInspector({
  incident,
  camera,
  onClose,
  onVerify,
  onResolve,
}: IncidentInspectorProps) {
  const [correctedPlate, setCorrectedPlate] = useState(
    incident.corrected_plate ?? incident.plate_text ?? '',
  );
  const [notes, setNotes] = useState(incident.verify_notes ?? '');
  const [dismissCleanup, setDismissCleanup] = useState(false);
  const [coveragePct, setCoveragePct] = useState('0.0');
  const [verifiedBy, setVerifiedBy] = useState<'camera_ai' | 'admin'>('admin');
  const [submitting, setSubmitting] = useState(false);
  const [videoError, setVideoError] = useState(false);
  const [plateImgError, setPlateImgError] = useState(false);
  const [failedKeyframes, setFailedKeyframes] = useState<Record<string, boolean>>({});

  useEffect(() => {
    setCorrectedPlate(incident.corrected_plate ?? incident.plate_text ?? '');
    setNotes(incident.verify_notes ?? '');
    setDismissCleanup(false);
    setVideoError(false);
    setPlateImgError(false);
    setFailedKeyframes({});
  }, [incident.event_id, incident.corrected_plate, incident.plate_text, incident.verify_notes]);

  const media = incident.media_urls;
  const clipUrl = resolveMediaUrl(media?.clip) ?? `/media/incidents/${incident.event_id}/clip_buffer.mp4`;
  const plateCropUrl = resolveMediaUrl(media?.best_plate_crop);

  const durationScore = Math.min(100, ((incident.duration_hours ?? 0) / 12) * 100);
  const ocrPct = Math.round((incident.ocr_confidence ?? 0) * 100);

  const handleVerify = async (action: 'approve' | 'reject') => {
    setSubmitting(true);
    try {
      await onVerify(incident.event_id, {
        action,
        corrected_plate: correctedPlate.trim() || undefined,
        notes: notes.trim() || undefined,
        dismiss_cleanup: action === 'reject' ? dismissCleanup : false,
      });
    } finally {
      setSubmitting(false);
    }
  };

  const handleResolve = async () => {
    const parsed = Number.parseFloat(coveragePct);
    const value = Number.isNaN(parsed) ? 0.0 : Math.max(0, Math.min(100, parsed));
    setSubmitting(true);
    try {
      await onResolve(incident.event_id, {
        post_cleanup_coverage_pct: value,
        verified_by: verifiedBy,
      });
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="flex flex-col rounded-2xl border border-slate-800 bg-slate-900/95 shadow-2xl">
      {/* Header */}
      <div className="flex items-start justify-between gap-3 border-b border-slate-800 px-4 py-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-sm font-bold text-slate-50">
              {camera?.name ?? incident.camera_id}
            </h2>
            <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-cyan-300">
              {incident.event_id}
            </span>
            <span
              className={`rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ring-1 ${
                incident.cleanup_status === 'resolved'
                  ? 'bg-emerald-500/20 text-emerald-300 ring-emerald-500/40'
                  : incident.severity_tier === 'critical'
                    ? 'bg-rose-500/20 text-rose-300 ring-rose-500/40'
                    : incident.severity_tier === 'medium'
                      ? 'bg-amber-500/20 text-amber-300 ring-amber-500/40'
                      : 'bg-blue-500/20 text-blue-300 ring-blue-500/40'
              }`}
            >
              {incident.cleanup_status === 'resolved' ? 'Resolved' : incident.severity_tier}
            </span>
          </div>
          <p className="mt-0.5 text-[11px] text-slate-400">
            Trigger: <span className="text-slate-200">{incident.trigger_path ?? 'unknown'}</span> ·
            Vehicle: <span className="text-slate-200">{incident.vehicle_class ?? 'none'}</span> ·
            Waste: <span className="text-slate-200">{incident.waste_class ?? 'garbage_bag'}</span>
          </p>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close inspector"
          className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="space-y-4 overflow-y-auto p-4">
        {/* DPDP Privacy Banner + 3 Masked Keyframes */}
        <section>
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">
              Evidence Strip (Masked Keyframes)
            </h3>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-300 ring-1 ring-emerald-500/30">
              <EyeOff className="h-3 w-3" />
              Non-offender faces &amp; unrelated plates masked
            </span>
          </div>
          <div className="grid grid-cols-3 gap-2.5">
            {KEYFRAME_ORDER.map((frameKey) => {
              const url = resolveMediaUrl(media?.masked_keyframes?.[frameKey]);
              const failed = failedKeyframes[frameKey];
              return (
                <div
                  key={frameKey}
                  className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950"
                >
                  <div className="border-b border-slate-800/80 px-2 py-1 text-[10px] font-semibold uppercase tracking-wide text-slate-400">
                    {frameKey.replace('_', ' ')}
                  </div>
                  {url && !failed ? (
                    <img
                      src={url}
                      alt={frameKey}
                      onError={() =>
                        setFailedKeyframes((prev) => ({ ...prev, [frameKey]: true }))
                      }
                      className="h-28 w-full object-cover"
                    />
                  ) : (
                    <div className="flex h-28 items-center justify-center px-2 text-center text-[11px] text-slate-500">
                      Keyframe unavailable
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>

        {/* Video Evidence Player */}
        <section>
          <div className="mb-1.5 flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-300">
            <Film className="h-3.5 w-3.5 text-cyan-400" />
            Event Clip Buffer
          </div>
          {!videoError ? (
            <video
              key={clipUrl}
              src={clipUrl}
              controls
              muted
              loop
              onError={() => setVideoError(true)}
              className="max-h-52 w-full rounded-xl border border-slate-800 bg-black"
            />
          ) : (
            <div className="flex h-24 items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-950/70 px-4 text-center text-xs text-slate-500">
              Clip buffer not mounted in <code className="mx-1 text-slate-400">/media/incidents/{incident.event_id}/</code>
            </div>
          )}
        </section>

        {/* Offender Vehicle & Plate OCR Box */}
        <section className="rounded-xl border border-slate-800 bg-slate-950/70 p-3.5">
          <div className="mb-2 flex items-center justify-between gap-2">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">
              Offender Vehicle &amp; Plate OCR
            </h3>
            <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] font-semibold text-slate-300">
              Status: {incident.plate_status ?? 'unknown'} · {ocrPct}% OCR conf
            </span>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <div className="flex items-center justify-center overflow-hidden rounded-lg border border-slate-800 bg-slate-900 p-2">
              {plateCropUrl && !plateImgError ? (
                <img
                  src={plateCropUrl}
                  alt="Best plate crop"
                  onError={() => setPlateImgError(true)}
                  className="max-h-20 w-full object-contain"
                />
              ) : (
                <div className="flex flex-col items-center gap-1 py-3 text-center text-[11px] text-slate-500">
                  <FileWarning className="h-4 w-4 text-slate-600" />
                  No plate crop
                </div>
              )}
            </div>

            <div className="space-y-2 sm:col-span-2">
              <div>
                <label className="mb-1 block text-[11px] font-medium text-slate-400">
                  Detected / Corrected Plate
                </label>
                <input
                  type="text"
                  value={correctedPlate}
                  onChange={(e) => setCorrectedPlate(e.target.value)}
                  placeholder="e.g. KA 01 AB 1234"
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 font-mono text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium text-slate-400">
                  Administrator Notes
                </label>
                <input
                  type="text"
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  placeholder="Optional verification notes…"
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
                />
              </div>
            </div>
          </div>

          {/* Mandatory Human-in-the-loop Disclaimer */}
          <div className="mt-3 flex items-start gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-200">
            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
            <span>
              Suspected illegal dumping — human administrator verification required prior to enforcement.
            </span>
          </div>

          {/* Verify / Reject Controls */}
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
            <label className="inline-flex items-center gap-1.5 text-[11px] text-slate-400">
              <input
                type="checkbox"
                checked={dismissCleanup}
                onChange={(e) => setDismissCleanup(e.target.checked)}
                className="rounded border-slate-700 bg-slate-900 text-cyan-500"
              />
              Also dismiss cleanup task on reject
            </label>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={submitting}
                onClick={() => handleVerify('reject')}
                className="inline-flex items-center gap-1.5 rounded-lg bg-rose-500/15 px-3 py-1.5 text-xs font-semibold text-rose-300 ring-1 ring-rose-500/40 transition hover:bg-rose-500/25 disabled:opacity-50"
              >
                <XCircle className="h-3.5 w-3.5" />
                Reject Plate
              </button>
              <button
                type="button"
                disabled={submitting}
                onClick={() => handleVerify('approve')}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500/20 px-3 py-1.5 text-xs font-semibold text-emerald-200 ring-1 ring-emerald-500/40 transition hover:bg-emerald-500/30 disabled:opacity-50"
              >
                <ShieldCheck className="h-3.5 w-3.5" />
                Approve Enforcement
              </button>
            </div>
          </div>
        </section>

        {/* Severity Breakdown Bar */}
        <section className="rounded-xl border border-slate-800 bg-slate-950/70 p-3.5">
          <div className="mb-2.5 flex items-center justify-between">
            <div className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-300">
              <Scale className="h-3.5 w-3.5 text-amber-400" />
              Severity Breakdown (P = {incident.severity_score.toFixed(1)}/100)
            </div>
            <span className="rounded bg-slate-800 px-2 py-0.5 text-[11px] font-semibold text-slate-200">
              Est. Waste: {incident.estimated_waste_kg.toFixed(0)} kg
            </span>
          </div>

          <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
            {[
              { label: 'A · Accumulation', val: incident.accumulation_pct, color: 'bg-rose-400' },
              { label: 'D · Duration', val: durationScore, color: 'bg-amber-400' },
              { label: 'E · Env Risk', val: incident.env_risk, color: 'bg-cyan-400' },
              { label: 'O · Obstruction', val: incident.obstruction, color: 'bg-violet-400' },
            ].map((item) => (
              <div key={item.label} className="rounded-lg bg-slate-900 p-2 ring-1 ring-slate-800">
                <div className="flex justify-between text-[10px] text-slate-400">
                  <span>{item.label}</span>
                  <span className="font-semibold text-slate-200">{item.val.toFixed(0)}</span>
                </div>
                <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className={`h-full rounded-full ${item.color}`}
                    style={{ width: `${Math.min(100, Math.max(0, item.val))}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* Cleanup Verification Action */}
        <section className="rounded-xl border border-slate-800 bg-slate-950/70 p-3.5">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">
              Cleanup Verification
            </h3>
            <span className="text-[11px] text-slate-400">
              Current status:{' '}
              <strong className="text-slate-200">{incident.cleanup_status}</strong>
            </span>
          </div>

          {incident.cleanup_status === 'resolved' ? (
            <div className="flex items-center gap-2 rounded-lg bg-emerald-500/15 px-3 py-2 text-xs text-emerald-200 ring-1 ring-emerald-500/30">
              <CheckCircle2 className="h-4 w-4 text-emerald-400" />
              Cleanup verified ({incident.post_cleanup_coverage_pct ?? 0}% residual coverage) by{' '}
              {incident.verified_by ?? 'admin'}.
            </div>
          ) : (
            <div className="flex flex-wrap items-end gap-2.5">
              <div>
                <label className="mb-1 block text-[11px] text-slate-400">
                  Post-Cleanup Coverage (%)
                </label>
                <input
                  type="number"
                  step="0.5"
                  min="0"
                  max="100"
                  value={coveragePct}
                  onChange={(e) => setCoveragePct(e.target.value)}
                  className="w-28 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-slate-400">Verified By</label>
                <select
                  value={verifiedBy}
                  onChange={(e) => setVerifiedBy(e.target.value as 'camera_ai' | 'admin')}
                  className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
                >
                  <option value="admin">admin</option>
                  <option value="camera_ai">camera_ai</option>
                </select>
              </div>
              <button
                type="button"
                disabled={submitting}
                onClick={handleResolve}
                className="ml-auto inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3.5 py-1.5 text-xs font-bold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-50"
              >
                <CheckCircle2 className="h-3.5 w-3.5" />
                Mark Cleanup Verified
              </button>
            </div>
          )}

          {incident.severity_tier === 'critical' && incident.cleanup_status !== 'resolved' && (
            <p className="mt-2 flex items-center gap-1 text-[11px] text-rose-300/90">
              <AlertTriangle className="h-3 w-3" />
              Resolving this critical stop automatically recalculates fleet routes.
            </p>
          )}
        </section>
      </div>
    </div>
  );
}
