import { describe, expect, it } from 'vitest';
import { resolveApiUrl, resolveMediaUrl } from '../api/client';
import type { Incident } from '../types';
import { filterIncidents, formatPlateDisplay, formatZoneType, upsertIncident } from '../utils/format';

function makeIncident(overrides: Partial<Incident> = {}): Incident {
  return {
    event_id: 'evt_1',
    camera_id: 'CAM_01',
    trigger_path: 'active_toss',
    offender_vehicle_id: 'veh_1',
    vehicle_class: 'motorcycle',
    waste_class: 'garbage_bag',
    stage1_confidence: 0.9,
    plate_text: null,
    plate_status: 'unreadable',
    ocr_confidence: 0.0,
    accumulation_pct: 65,
    duration_hours: 1.5,
    env_risk: 95,
    obstruction: 70,
    severity_score: 82.5,
    severity_tier: 'critical',
    estimated_waste_kg: 450,
    verification_status: 'awaiting_verification',
    cleanup_status: 'queued',
    masked_keyframes: {},
    selected_crops: [],
    clip_buffer_mp4: null,
    best_plate_crop: null,
    detected_at: '2026-12-02T04:00:00Z',
    created_at: '2026-12-02T04:00:01Z',
    ...overrides,
  };
}

describe('CivicSweep frontend helpers', () => {
  it('resolves API and media paths cleanly', () => {
    expect(resolveApiUrl('/api/incidents')).toBe('/api/incidents');
    expect(resolveApiUrl('api/health')).toBe('/api/health');
    expect(resolveMediaUrl(null)).toBeNull();
    expect(resolveMediaUrl('/media/incidents/evt_1/masked_keyframes/pre_throw.jpg')).toBe(
      '/media/incidents/evt_1/masked_keyframes/pre_throw.jpg',
    );
  });

  it('formats plates and zone types', () => {
    expect(formatPlateDisplay(makeIncident({ corrected_plate: 'KA 01 AB 1234', plate_text: 'KA01' }))).toBe(
      'KA 01 AB 1234',
    );
    expect(formatPlateDisplay(makeIncident({ plate_status: 'pedestrian_no_vehicle' }))).toBe('Pedestrian');
    expect(formatPlateDisplay(makeIncident())).toBe('Unreadable Plate');
    expect(formatZoneType('high_traffic_junction')).toBe('High Traffic Junction');
  });

  it('filters incidents by queue tab', () => {
    const list = [
      makeIncident({ event_id: 'crit_1', severity_tier: 'critical', cleanup_status: 'queued' }),
      makeIncident({
        event_id: 'med_1',
        severity_tier: 'medium',
        verification_status: 'verified',
        cleanup_status: 'assigned',
      }),
      makeIncident({
        event_id: 'res_1',
        severity_tier: 'critical',
        verification_status: 'verified',
        cleanup_status: 'resolved',
      }),
    ];

    expect(filterIncidents(list, 'all')).toHaveLength(3);
    expect(filterIncidents(list, 'awaiting_verification').map((i) => i.event_id)).toEqual(['crit_1']);
    expect(filterIncidents(list, 'critical').map((i) => i.event_id)).toEqual(['crit_1']);
    expect(filterIncidents(list, 'resolved').map((i) => i.event_id)).toEqual(['res_1']);
  });

  it('upserts incidents without duplicating event_id', () => {
    const initial = [makeIncident({ event_id: 'evt_1', severity_score: 50 })];
    const updated = upsertIncident(initial, makeIncident({ event_id: 'evt_1', severity_score: 88 }));
    expect(updated).toHaveLength(1);
    expect(updated[0].severity_score).toBe(88);

    const added = upsertIncident(updated, makeIncident({ event_id: 'evt_2' }));
    expect(added).toHaveLength(2);
    expect(added[0].event_id).toBe('evt_2');
  });
});
