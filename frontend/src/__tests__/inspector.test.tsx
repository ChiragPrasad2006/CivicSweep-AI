import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import { CaseInspector, correctedPlate } from '../components/inspector/CaseInspector';
import type { Incident } from '../types';

const base: Incident = {
  event_id: 'evt_t',
  camera_id: 'CAM_01',
  trigger_path: null,
  offender_vehicle_id: null,
  vehicle_class: 'car',
  waste_class: null,
  stage1_confidence: null,
  plate_text: 'KA01AB1234',
  plate_status: 'read',
  ocr_confidence: 0.9,
  accumulation_pct: 50,
  duration_hours: 1,
  env_risk: 50,
  obstruction: 50,
  severity_score: 60,
  severity_tier: 'medium',
  estimated_waste_kg: 100,
  verification_status: 'awaiting_verification',
  cleanup_status: 'queued',
  masked_keyframes: {},
  selected_crops: [],
  clip_buffer_mp4: null,
  best_plate_crop: null,
  detected_at: new Date().toISOString(),
  created_at: new Date().toISOString(),
};

const renderCase = (inc: Incident) =>
  render(<CaseInspector incident={inc} onClose={vi.fn()} onVerify={vi.fn()} onResolve={vi.fn()} />);

describe('plate correction', () => {
  it('sends nothing when the operator left the OCR reading alone', () => {
    expect(correctedPlate('KA01AB1234', base)).toBeUndefined();
    expect(correctedPlate('ka 01 ab 1234', base)).toBeUndefined();
    expect(correctedPlate('  ', base)).toBeUndefined();
  });

  it('sends a real correction', () => {
    expect(correctedPlate('KA01AB1284', base)).toBe('KA01AB1284');
    expect(correctedPlate('KA01AB1234', { plate_text: null, corrected_plate: null })).toBe('KA01AB1234');
  });
});

describe('decision bar', () => {
  it('lets a rejected case whose cleanup is still queued be marked cleared', () => {
    renderCase({ ...base, verification_status: 'rejected' });
    expect(screen.getByText(/Rejected\. No enforcement\./)).toBeTruthy();
    expect(screen.getByRole('button', { name: /Mark cleared/ })).toBeTruthy();
  });

  it('offers nothing more once a rejection also cancelled the cleanup', () => {
    renderCase({ ...base, verification_status: 'rejected', cleanup_status: 'resolved', post_cleanup_coverage_pct: null });
    expect(screen.getByText(/The cleanup was cancelled too\./)).toBeTruthy();
    expect(screen.queryByRole('button', { name: /Mark cleared/ })).toBeNull();
  });
});
