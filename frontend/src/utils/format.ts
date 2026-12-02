import type { Incident, IncidentFilter } from '../types';

export function formatTimeAgo(iso: string | undefined | null): string {
  if (!iso) return 'Just now';
  const ts = Date.parse(iso);
  if (Number.isNaN(ts)) return iso;
  const diffSec = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (diffSec < 60) return `${diffSec}s ago`;
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;
  return `${Math.floor(diffHr / 24)}d ago`;
}

export function formatPlateDisplay(incident: Pick<Incident, 'corrected_plate' | 'plate_text' | 'plate_status'>): string {
  if (incident.corrected_plate) return incident.corrected_plate;
  if (incident.plate_text) return incident.plate_text;
  if (incident.plate_status === 'pedestrian_no_vehicle') return 'Pedestrian';
  return 'Unreadable Plate';
}

export function formatZoneType(zoneType: string): string {
  return zoneType
    .split('_')
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ');
}

export function filterIncidents(incidents: Incident[], filter: IncidentFilter): Incident[] {
  switch (filter) {
    case 'awaiting_verification':
      return incidents.filter((inc) => inc.verification_status === 'awaiting_verification');
    case 'critical':
      return incidents.filter((inc) => inc.severity_tier === 'critical' && inc.cleanup_status !== 'resolved');
    case 'resolved':
      return incidents.filter((inc) => inc.cleanup_status === 'resolved');
    case 'all':
    default:
      return incidents;
  }
}

export function upsertIncident(list: Incident[], incoming: Incident): Incident[] {
  const idx = list.findIndex((item) => item.event_id === incoming.event_id);
  if (idx === -1) {
    return [incoming, ...list];
  }
  const next = [...list];
  next[idx] = { ...next[idx], ...incoming };
  return next;
}
