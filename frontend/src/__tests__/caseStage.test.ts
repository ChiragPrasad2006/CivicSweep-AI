import { describe, expect, it } from 'vitest';
import {
  alertCaseId,
  caseStage,
  formatAge,
  formatPlateParts,
  isCommercialVehicle,
  isPlausiblePlate,
  parseCoverage,
  sortQueue,
} from '../utils/caseStage';
import type { CleanupStatus, SeverityTier, VerificationStatus } from '../types';

function c(
  id: string,
  verification_status: VerificationStatus,
  cleanup_status: CleanupStatus,
  severity_score = 50,
  severity_tier: SeverityTier = 'medium',
) {
  return { id, verification_status, cleanup_status, severity_score, severity_tier };
}

describe('caseStage', () => {
  it('maps every status combination onto the lifecycle', () => {
    expect(caseStage(c('a', 'awaiting_verification', 'queued'))).toEqual({
      stage: 'under_review',
      rejected: false,
      label: 'Under review',
    });
    expect(caseStage(c('a', 'awaiting_verification', 'assigned')).stage).toBe('under_review');
    expect(caseStage(c('a', 'verified', 'queued')).stage).toBe('dispatched');
    expect(caseStage(c('a', 'verified', 'assigned')).label).toBe('Dispatched');
    expect(caseStage(c('a', 'rejected', 'queued'))).toEqual({
      stage: 'under_review',
      rejected: true,
      label: 'Rejected',
    });
    expect(caseStage(c('a', 'verified', 'resolved')).stage).toBe('cleared');
    expect(caseStage(c('a', 'awaiting_verification', 'resolved')).stage).toBe('cleared');
    // Rejected and later cleaned by a truck: has a coverage reading.
    expect(caseStage({ ...c('a', 'rejected', 'resolved'), post_cleanup_coverage_pct: 2 })).toMatchObject({
      stage: 'cleared',
      rejected: true,
    });
    // Rejected with "cancel the cleanup": resolved with no reading, never shown as cleared.
    expect(caseStage(c('a', 'rejected', 'resolved'))).toMatchObject({
      stage: 'under_review',
      rejected: true,
      cancelled: true,
      label: 'Rejected, cleanup cancelled',
    });
  });

  it('sorts cancelled cases with the closed ones', () => {
    const list = [c('cancelled', 'rejected', 'resolved', 99, 'critical'), c('review', 'awaiting_verification', 'queued', 10, 'low')];
    expect(sortQueue(list).map((x) => x.id)).toEqual(['review', 'cancelled']);
  });
});

describe('form checks', () => {
  it('accepts plausible Indian plates only', () => {
    expect(isPlausiblePlate('KA04 MN 2231')).toBe(true);
    expect(isPlausiblePlate('22BH1234AA')).toBe(true);
    expect(isPlausiblePlate('KA04 MN 2231 JAR')).toBe(false);
    expect(isPlausiblePlate('HELLO')).toBe(false);
  });

  it('parses the waste-left reading as 0 to 100', () => {
    expect(parseCoverage('0')).toBe(0);
    expect(parseCoverage('12.5')).toBe(12.5);
    expect(parseCoverage('100')).toBe(100);
    expect(parseCoverage('150')).toBeNull();
    expect(parseCoverage('-5')).toBeNull();
    expect(parseCoverage('')).toBeNull();
  });
});

describe('sortQueue', () => {
  it('puts cases under review first, then dispatched, rejected, cleared; score descending within', () => {
    const list = [
      c('cleared', 'verified', 'resolved', 99, 'critical'),
      c('dispatched', 'verified', 'assigned', 90, 'critical'),
      c('review-low', 'awaiting_verification', 'queued', 30, 'low'),
      c('rejected', 'rejected', 'queued', 95, 'critical'),
      c('review-high', 'awaiting_verification', 'queued', 82, 'critical'),
    ];
    expect(sortQueue(list).map((x) => x.id)).toEqual([
      'review-high',
      'review-low',
      'dispatched',
      'rejected',
      'cleared',
    ]);
  });
});

describe('formatPlateParts', () => {
  it('groups standard and BH-series registrations', () => {
    expect(formatPlateParts('KA01AB1234')).toEqual(['KA', '01', 'AB', '1234']);
    expect(formatPlateParts('ka 05 mh 77')).toEqual(['KA', '05', 'MH', '77']);
    expect(formatPlateParts('KA5M1')).toEqual(['KA', '05', 'M', '1']);
    expect(formatPlateParts('22BH1234AA')).toEqual(['22', 'BH', '1234', 'AA']);
    expect(formatPlateParts('TEMP-42')).toEqual(['TEMP-42']);
    expect(formatPlateParts(null)).toEqual([]);
    expect(formatPlateParts('')).toEqual([]);
  });

  it('flags commercial vehicle classes for yellow plates', () => {
    expect(isCommercialVehicle('truck')).toBe(true);
    expect(isCommercialVehicle('auto_rickshaw')).toBe(true);
    expect(isCommercialVehicle('motorcycle')).toBe(false);
    expect(isCommercialVehicle(null)).toBe(false);
  });
});

describe('alertCaseId', () => {
  it('reads the case id from the live-feed critical toast detail', () => {
    // Must match the detail string written in App.tsx handleWsMessage for incident_created.
    const inc = { event_id: 'evt_4_person_1', severity_score: 82.4 };
    const detail = `Event ${inc.event_id} Â· Severity ${Math.round(inc.severity_score)}/100`;
    expect(alertCaseId(detail)).toBe('evt_4_person_1');
    expect(alertCaseId('Request failed: 500')).toBeNull();
  });
});

describe('formatAge with a bad timestamp', () => {
  it('says the time is unknown instead of printing nothing', () => {
    expect(formatAge('not a date')).toBe('at an unknown time');
  });
});
