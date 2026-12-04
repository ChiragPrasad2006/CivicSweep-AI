import { AlertTriangle } from 'lucide-react';
import type { CameraZone, Incident } from '../types';
import { formatAge } from '../utils/caseStage';

export interface CriticalAlert {
  id: string;
  title: string;
  detail: string;
  caseId: string | null;
  ts: number;
}

/**
 * Newest first. The feed can repeat a case (e.g. after a reconnect): keep one alert per case,
 * and never bring back a case the operator has already acknowledged or opened.
 */
export function addAlert(
  prev: CriticalAlert[],
  next: CriticalAlert,
  acknowledgedCaseIds: ReadonlySet<string> = new Set(),
): CriticalAlert[] {
  if (next.caseId && (acknowledgedCaseIds.has(next.caseId) || prev.some((a) => a.caseId === next.caseId))) {
    return prev;
  }
  return [next, ...prev];
}

interface CriticalAlertBannerProps {
  alerts: CriticalAlert[];
  incidents: Incident[];
  cameras: CameraZone[];
  onOpenCase: (alert: CriticalAlert) => void;
  onAcknowledge: (alertId: string) => void;
  onAcknowledgeAll: () => void;
}

/**
 * Persistent until acknowledged. Shows the newest unacknowledged critical alert in
 * full and counts the rest; it never times out.
 */
export function CriticalAlertBanner({
  alerts,
  incidents,
  cameras,
  onOpenCase,
  onAcknowledge,
  onAcknowledgeAll,
}: CriticalAlertBannerProps) {
  if (alerts.length === 0) return null;
  const top = alerts[0];
  const more = alerts.length - 1;
  const inc = top.caseId ? incidents.find((i) => i.event_id === top.caseId) : undefined;
  const cam = inc ? cameras.find((c) => c.camera_id === inc.camera_id) : undefined;

  // The raw feed title is shouty ("CRITICAL dump detected…"); only use our own wording.
  const message = inc
    ? `New critical case at ${cam?.name ?? inc.camera_id}. Severity ${Math.round(inc.severity_score)}, detected ${formatAge(inc.detected_at)}.`
    : top.caseId
      ? `New critical case ${top.caseId}. Loading its details.`
      : `${top.title}. ${top.detail}`;

  return (
    <div
      role="alert"
      className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-rule border-l-[6px] border-l-critical bg-surface px-4 py-2"
    >
      <AlertTriangle className="h-4 w-4 shrink-0 text-critical" aria-hidden="true" />
      <p className="min-w-0 flex-1 font-semibold text-ink">
        {message}
        {more > 0 && (
          <span className="ml-2 font-normal text-ink-muted">
            {more} more critical {more === 1 ? 'alert' : 'alerts'} not acknowledged.
          </span>
        )}
      </p>
      <div className="flex items-center gap-2">
        {top.caseId && (
          <button type="button" className="btn btn-primary" onClick={() => onOpenCase(top)}>
            Open case
          </button>
        )}
        <button type="button" className="btn" onClick={() => onAcknowledge(top.id)}>
          Acknowledge
        </button>
        {more > 0 && (
          <button type="button" className="btn" onClick={onAcknowledgeAll}>
            Acknowledge all
          </button>
        )}
      </div>
    </div>
  );
}
