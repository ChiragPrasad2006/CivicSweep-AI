import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import { addAlert, CriticalAlertBanner, type CriticalAlert } from '../components/CriticalAlertBanner';
import { CaseQueue } from '../components/CaseQueue';

const alert = (id: string, caseId: string | null): CriticalAlert => ({
  id,
  title: 'CRITICAL dump detected at X',
  detail: caseId ? `Event ${caseId} · Severity 80/100` : 'Request failed',
  caseId,
  ts: 0,
});

describe('critical alerts', () => {
  it('keeps one alert per case, newest first', () => {
    let list = addAlert([], alert('1', 'evt_a'));
    list = addAlert(list, alert('2', 'evt_b'));
    list = addAlert(list, alert('3', 'evt_a')); // repeat from the feed
    expect(list.map((a) => a.id)).toEqual(['2', '1']);
    // Alerts without a case (e.g. a failed action) are never merged.
    list = addAlert(list, alert('4', null));
    list = addAlert(list, alert('5', null));
    expect(list).toHaveLength(4);
  });

  it('does not bring back a case the operator already acknowledged', () => {
    const acked = new Set(['evt_a']);
    expect(addAlert([], alert('1', 'evt_a'), acked)).toEqual([]);
    expect(addAlert([], alert('2', 'evt_b'), acked).map((a) => a.id)).toEqual(['2']);
    // Alerts without a case are unaffected.
    expect(addAlert([], alert('3', null), acked)).toHaveLength(1);
  });

  it('never shows the raw feed title while a case is still loading', () => {
    render(
      <CriticalAlertBanner
        alerts={[alert('1', 'evt_new')]}
        incidents={[]}
        cameras={[]}
        onOpenCase={vi.fn()}
        onAcknowledge={vi.fn()}
        onAcknowledgeAll={vi.fn()}
      />,
    );
    expect(screen.getByRole('alert').textContent).toContain('New critical case evt_new. Loading its details.');
    expect(screen.getByRole('alert').textContent).not.toContain('CRITICAL');
  });
});

describe('case queue states', () => {
  const base = {
    cases: [],
    counts: { all: 0, awaiting_verification: 0, critical: 0, resolved: 0 },
    cameras: [],
    filter: 'all' as const,
    onFilterChange: vi.fn(),
    selectedId: null,
    onSelect: vi.fn(),
    pulsingIds: new Set<string>(),
  };

  it('says the server is unreachable, not "no cases", when the first load fails', () => {
    render(<CaseQueue {...base} loading={false} hasAnyCases={false} loadFailed />);
    expect(screen.getByText("Cases can't load until the server responds.")).toBeTruthy();
    expect(screen.queryByText('No cases yet.')).toBeNull();
  });

  it('says there are no cases when the load worked and the list is empty', () => {
    render(<CaseQueue {...base} loading={false} hasAnyCases={false} loadFailed={false} />);
    expect(screen.getByText('No cases yet.')).toBeTruthy();
  });

  it('shows the loading copy before anything arrives', () => {
    render(<CaseQueue {...base} loading hasAnyCases={false} loadFailed={false} />);
    expect(screen.getByText('Loading cases from the CivicSweep server.')).toBeTruthy();
  });
});
