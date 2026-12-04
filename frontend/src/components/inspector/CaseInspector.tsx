import { useEffect, useRef, useState } from 'react';
import { Check, X } from 'lucide-react';
import type { CameraZone, Incident, ResolvePayload, VerifyPayload } from '../../types';
import { useCaseShortcuts } from '../../hooks/useCaseShortcuts';
import { caseStage, formatAge, isPlausiblePlate, parseCoverage } from '../../utils/caseStage';
import { formatZoneType } from '../../utils/format';
import { LifecycleStepper } from '../ui/LifecycleStepper';
import { Kbd } from '../ui/primitives';
import { EvidencePanel, PlatePanel, SeverityBreakdown } from './sections';

interface CaseInspectorProps {
  incident: Incident;
  camera?: CameraZone;
  onClose: () => void;
  onVerify: (eventId: string, payload: VerifyPayload) => Promise<void>;
  onResolve: (eventId: string, payload: ResolvePayload) => Promise<void>;
}

/** A network failure has no server message; say so instead of echoing "Failed to fetch". */
export function describeError(err: unknown): string {
  if (err instanceof TypeError) return 'no response from the server';
  return err instanceof Error && err.message ? err.message : 'no response from the server';
}

/** The plate to send as a correction, or undefined when the operator left the reading as it was. */
export function correctedPlate(
  typed: string,
  incident: Pick<Incident, 'plate_text' | 'corrected_plate'>,
): string | undefined {
  const norm = (s: string | null | undefined) => (s ?? '').replace(/[\s-]/g, '').toUpperCase();
  const value = typed.trim();
  if (!value) return undefined;
  if (norm(value) === norm(incident.corrected_plate ?? incident.plate_text)) return undefined;
  return value;
}

export function CaseInspector({ incident, camera, onClose, onVerify, onResolve }: CaseInspectorProps) {
  const [plate, setPlate] = useState(incident.corrected_plate ?? incident.plate_text ?? '');
  const [notes, setNotes] = useState(incident.verify_notes ?? '');
  const [dismissCleanup, setDismissCleanup] = useState(false);
  const [coverage, setCoverage] = useState('0');
  const [verifiedBy, setVerifiedBy] = useState<'camera_ai' | 'admin'>('admin');
  const [submitting, setSubmitting] = useState<null | 'approve' | 'reject' | 'clear'>(null);
  const [error, setError] = useState<string | null>(null);
  // State updates are async, so two quick key presses could both see "not submitting".
  const inFlight = useRef(false);

  useEffect(() => {
    setPlate(incident.corrected_plate ?? incident.plate_text ?? '');
    setNotes(incident.verify_notes ?? '');
    setDismissCleanup(false);
    setError(null);
  }, [incident.event_id, incident.corrected_plate, incident.plate_text, incident.verify_notes]);

  const info = caseStage(incident);
  const reviewing = info.stage === 'under_review' && !info.rejected;
  // A rejection without "cancel the cleanup" leaves the waste queued for the trucks,
  // so it must still be possible to mark it cleared.
  const canClear = info.stage === 'dispatched' || (info.rejected && !info.cancelled && info.stage !== 'cleared');

  const coverageValue = parseCoverage(coverage);
  const plateWarning =
    plate.trim() !== '' && !isPlausiblePlate(plate)
      ? "This doesn't look like an Indian registration. Check it before approving."
      : null;

  const verify = async (action: 'approve' | 'reject') => {
    if (!reviewing || inFlight.current) return;
    inFlight.current = true;
    setSubmitting(action);
    setError(null);
    try {
      await onVerify(incident.event_id, {
        action,
        // Only a real correction; re-sending the OCR reading would record it as operator-corrected.
        corrected_plate: correctedPlate(plate, incident),
        notes: notes.trim() || undefined,
        dismiss_cleanup: action === 'reject' ? dismissCleanup : false,
      });
    } catch (err) {
      const what = action === 'approve' ? 'Approval' : 'Rejection';
      setError(`${what} not saved: ${describeError(err)}. Try again.`);
    } finally {
      inFlight.current = false;
      setSubmitting(null);
    }
  };

  const clear = async () => {
    if (!canClear || inFlight.current) return;
    if (coverageValue === null) {
      setError('Enter how much waste is left, from 0 to 100%.');
      return;
    }
    inFlight.current = true;
    setSubmitting('clear');
    setError(null);
    try {
      await onResolve(incident.event_id, {
        post_cleanup_coverage_pct: coverageValue,
        verified_by: verifiedBy,
      });
    } catch (err) {
      setError(`Clearance not saved: ${describeError(err)}. Try again.`);
    } finally {
      inFlight.current = false;
      setSubmitting(null);
    }
  };

  useCaseShortcuts({
    onApprove: () => void verify('approve'),
    onReject: () => void verify('reject'),
    onClear: () => void clear(),
    onClose,
  });

  return (
    <aside
      aria-label={`Case ${incident.event_id}`}
      className="sheet-in flex h-full min-h-0 flex-col bg-surface"
    >
      {/* Case header + lifecycle */}
      <header className="border-b border-rule px-4 pb-3.5 pt-3">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <p className="text-meta text-ink-muted">Case {incident.event_id}</p>
            <h2 className="truncate text-title font-bold">{camera?.name ?? incident.camera_id}</h2>
            <p className="text-meta text-ink-muted">
              {camera ? `${camera.camera_id}, ${formatZoneType(camera.zone_type).toLowerCase()} zone. ` : ''}
              Detected {formatAge(incident.detected_at)}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="btn shrink-0 gap-1.5 px-2"
            aria-label="Close case (Esc)"
          >
            <X className="h-4 w-4" aria-hidden="true" />
            <Kbd>Esc</Kbd>
          </button>
        </div>
        <div className="mt-3.5">
          <LifecycleStepper info={info} />
        </div>
      </header>

      {/* Evidence and correction scroll; the decision bar does not */}
      <div className="min-h-0 flex-1 overflow-y-auto">
        <EvidencePanel incident={incident} />
        <PlatePanel
          incident={incident}
          plate={plate}
          onPlateChange={setPlate}
          notes={notes}
          onNotesChange={setNotes}
          editable={reviewing}
        />
        <SeverityBreakdown incident={incident} />
      </div>

      {/* Decision bar */}
      <footer className="border-t-2 border-ink bg-surface px-4 py-3">
        {error && (
          <p role="alert" className="mb-2 border-l-2 border-l-critical pl-2 font-medium text-critical">
            {error}
          </p>
        )}

        {reviewing && (
          <>
            {plateWarning && (
              <p role="status" className="mb-2 border-l-2 border-l-medium pl-2 text-meta font-medium text-medium-ink">
                {plateWarning}
              </p>
            )}
            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-x-4 gap-y-1">
              <p className="text-meta text-ink-muted">Human review is required before enforcement.</p>
              <label className="inline-flex items-center gap-2 text-meta text-ink">
                <input
                  type="checkbox"
                  checked={dismissCleanup}
                  onChange={(e) => setDismissCleanup(e.target.checked)}
                  className="h-4 w-4 accent-[var(--color-ink)]"
                />
                On reject, also cancel the cleanup
              </label>
            </div>
            <div className="grid grid-cols-[1fr_1.6fr] gap-2">
              <button
                type="button"
                className="btn btn-danger h-10 justify-between"
                disabled={submitting !== null}
                onClick={() => void verify('reject')}
              >
                <span className="inline-flex items-center gap-2">
                  <X className="h-4 w-4" aria-hidden="true" />
                  {submitting === 'reject' ? 'Rejectingâ€¦' : 'Reject'}
                </span>
                <Kbd>R</Kbd>
              </button>
              <button
                type="button"
                className="btn btn-primary h-10 justify-between"
                disabled={submitting !== null}
                onClick={() => void verify('approve')}
              >
                <span className="inline-flex items-center gap-2">
                  <Check className="h-4 w-4" aria-hidden="true" />
                  {submitting === 'approve' ? 'Approvingâ€¦' : 'Approve enforcement'}
                </span>
                <Kbd>A</Kbd>
              </button>
            </div>
          </>
        )}

        {info.rejected && info.stage !== 'cleared' && (
          <p className={`text-ink ${canClear ? 'mb-2.5' : ''}`}>
            <span className="font-semibold">Rejected. No enforcement.</span>{' '}
            <span className="text-ink-muted">
              {info.cancelled
                ? 'The cleanup was cancelled too.'
                : 'The cleanup stays queued for the trucks. Mark it cleared once the waste is gone.'}
            </span>
          </p>
        )}

        {canClear && (
          <div className="grid grid-cols-[auto_auto_1fr] items-end gap-2">
            <label className="block">
              <span className="mb-1 block text-meta text-ink-muted">Waste left after cleanup</span>
              <span className="flex items-center gap-1">
                <input
                  type="number"
                  min={0}
                  max={100}
                  step={0.5}
                  value={coverage}
                  onChange={(e) => {
                    setCoverage(e.target.value);
                    setError(null);
                  }}
                  aria-invalid={coverageValue === null}
                  className={`field w-20 ${coverageValue === null ? 'border-critical' : ''}`}
                />
                <span className="text-ink-muted">%</span>
              </span>
            </label>
            <label className="block">
              <span className="mb-1 block text-meta text-ink-muted">Checked by</span>
              <select
                value={verifiedBy}
                onChange={(e) => setVerifiedBy(e.target.value as 'camera_ai' | 'admin')}
                className="field w-auto"
              >
                <option value="admin">Operator</option>
                <option value="camera_ai">Camera AI</option>
              </select>
            </label>
            <button
              type="button"
              className="btn btn-primary h-10 justify-between"
              disabled={submitting !== null}
              onClick={() => void clear()}
            >
              <span>{submitting === 'clear' ? 'Marking clearedâ€¦' : 'Mark cleared'}</span>
              <Kbd>C</Kbd>
            </button>
            {incident.severity_tier === 'critical' && (
              <p className="col-span-3 text-meta text-ink-muted">
                Clearing a critical stop re-plans both truck routes.
              </p>
            )}
          </div>
        )}

        {info.stage === 'cleared' && (
          <p className="font-semibold text-cleared">
            Cleared
            <span className="font-normal text-ink">
              {' '}
              by {incident.verified_by === 'camera_ai' ? 'camera AI' : 'operator'}.{' '}
              {incident.post_cleanup_coverage_pct == null
                ? 'Waste left was not recorded.'
                : `${incident.post_cleanup_coverage_pct}% waste left on site.`}
            </span>
          </p>
        )}
      </footer>
    </aside>
  );
}
