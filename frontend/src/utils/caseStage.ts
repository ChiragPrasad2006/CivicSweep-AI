import type { Incident, SeverityTier } from '../types';

/** The enforcement lifecycle every incident moves through. */
export type CaseStage = 'detected' | 'under_review' | 'dispatched' | 'cleared';

export const STAGES: { id: CaseStage; label: string }[] = [
  { id: 'detected', label: 'Detected' },
  { id: 'under_review', label: 'Under review' },
  { id: 'dispatched', label: 'Dispatched' },
  { id: 'cleared', label: 'Cleared' },
];

export interface CaseStageInfo {
  stage: CaseStage;
  /** Rejected cases stop at review: no enforcement, no further steps. */
  rejected: boolean;
  /** Rejected with the cleanup dismissed: closed without anyone cleaning the site. */
  cancelled?: boolean;
  label: string;
}

type StageFields = Pick<Incident, 'verification_status' | 'cleanup_status'> &
  Partial<Pick<Incident, 'post_cleanup_coverage_pct'>>;

export function caseStage(incident: StageFields): CaseStageInfo {
  if (incident.cleanup_status === 'resolved') {
    // A reject with "dismiss cleanup" resolves the task without a coverage reading.
    if (incident.verification_status === 'rejected' && incident.post_cleanup_coverage_pct == null) {
      return { stage: 'under_review', rejected: true, cancelled: true, label: 'Rejected, cleanup cancelled' };
    }
    return { stage: 'cleared', rejected: incident.verification_status === 'rejected', label: 'Cleared' };
  }
  if (incident.verification_status === 'rejected') {
    return { stage: 'under_review', rejected: true, label: 'Rejected' };
  }
  if (incident.verification_status === 'verified') {
    return { stage: 'dispatched', rejected: false, label: 'Dispatched' };
  }
  return { stage: 'under_review', rejected: false, label: 'Under review' };
}

export function stageIndex(stage: CaseStage): number {
  return STAGES.findIndex((s) => s.id === stage);
}

const SEVERITY_RANK: Record<SeverityTier, number> = { critical: 0, medium: 1, low: 2 };

function queueRank(incident: StageFields): number {
  const info = caseStage(incident);
  if (info.stage === 'cleared' || info.cancelled) return 3;
  if (info.rejected) return 2;
  if (info.stage === 'under_review') return 0;
  return 1; // dispatched
}

/** Under review first, then dispatched, then rejected, then cleared; severity score descending within each. */
export function sortQueue<T extends StageFields & Pick<Incident, 'severity_score' | 'severity_tier'>>(
  incidents: T[],
): T[] {
  return [...incidents].sort((a, b) => {
    const r = queueRank(a) - queueRank(b);
    if (r !== 0) return r;
    const s = b.severity_score - a.severity_score;
    if (s !== 0) return s;
    return SEVERITY_RANK[a.severity_tier] - SEVERITY_RANK[b.severity_tier];
  });
}

/**
 * Split an Indian registration into display groups: "KA01AB1234" -> ["KA", "01", "AB", "1234"].
 * Anything that doesn't match the standard pattern is returned as one group, uppercased.
 */
export function formatPlateParts(raw: string | null | undefined): string[] {
  if (!raw) return [];
  const compact = raw.toUpperCase().replace(/[^A-Z0-9]/g, '');
  const m = compact.match(/^([A-Z]{2})(\d{1,2})([A-Z]{0,3})(\d{1,4})$/);
  if (m) return [m[1], m[2].padStart(2, '0'), m[3], m[4]].filter(Boolean);
  const bh = compact.match(/^(\d{2})(BH)(\d{4})([A-Z]{1,2})$/);
  if (bh) return [bh[1], bh[2], bh[3], bh[4]];
  return [raw.trim().toUpperCase()];
}

/** Vehicle classes that carry yellow commercial plates. */
export function isCommercialVehicle(vehicleClass: string | null | undefined): boolean {
  if (!vehicleClass) return false;
  return /truck|tempo|auto|rickshaw|bus|van|lorry|goods|commercial/i.test(vehicleClass);
}

/**
 * Extract the case id from a critical toast detail. App's live-feed handler writes
 * `Event <event_id> · Severity <n>/100`; returns null for any other detail.
 */
export function alertCaseId(detail: string): string | null {
  const m = detail.match(/^Event (\S+)/);
  return m ? m[1] : null;
}

/** True when the text looks like an Indian registration (standard or BH series). */
export function isPlausiblePlate(raw: string): boolean {
  const c = raw.toUpperCase().replace(/[^A-Z0-9]/g, '');
  return /^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{1,4}$/.test(c) || /^\d{2}BH\d{4}[A-Z]{1,2}$/.test(c);
}

/** Parse the post-cleanup waste reading; null unless it is a number from 0 to 100. */
export function parseCoverage(raw: string): number | null {
  if (raw.trim() === '') return null;
  const n = Number(raw);
  return Number.isFinite(n) && n >= 0 && n <= 100 ? n : null;
}

export function formatAge(iso: string | null | undefined, now: number = Date.now()): string {
  if (!iso) return 'just now';
  const ts = Date.parse(iso);
  if (Number.isNaN(ts)) return 'at an unknown time';
  const sec = Math.max(0, Math.floor((now - ts) / 1000));
  if (sec < 60) return `${sec} s ago`;
  const min = Math.floor(sec / 60);
  if (min < 60) return `${min} min ago`;
  const hr = Math.floor(min / 60);
  if (hr < 24) return `${hr} h ago`;
  return `${Math.floor(hr / 24)} d ago`;
}

export function severityLabel(tier: SeverityTier): string {
  return tier === 'critical' ? 'Critical' : tier === 'medium' ? 'Medium' : 'Low';
}
