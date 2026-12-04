import { useEffect, useRef } from 'react';
import type { CameraZone, Incident, IncidentFilter } from '../types';
import { caseStage, formatAge } from '../utils/caseStage';
import { IncidentPlate } from './ui/NumberPlate';
import { Kbd, SEVERITY_BORDER, SEVERITY_TEXT, StateMessage } from './ui/primitives';

interface CaseQueueProps {
  /** Already filtered and sorted; this is the J/K order. */
  cases: Incident[];
  counts: Record<IncidentFilter, number>;
  cameras: CameraZone[];
  filter: IncidentFilter;
  onFilterChange: (filter: IncidentFilter) => void;
  selectedId: string | null;
  onSelect: (eventId: string) => void;
  loading: boolean;
  hasAnyCases: boolean;
  /** The last load failed; an empty list then means "unknown", not "no cases". */
  loadFailed: boolean;
  pulsingIds: Set<string>;
}

const FILTERS: { id: IncidentFilter; label: string; empty: string }[] = [
  { id: 'awaiting_verification', label: 'Review', empty: 'No cases awaiting review.' },
  { id: 'critical', label: 'Critical', empty: 'No open critical cases.' },
  { id: 'resolved', label: 'Cleared', empty: 'Nothing cleared yet this shift.' },
  { id: 'all', label: 'All', empty: 'No cases.' },
];

export function CaseQueue({
  cases,
  counts,
  cameras,
  filter,
  onFilterChange,
  selectedId,
  onSelect,
  loading,
  hasAnyCases,
  loadFailed,
  pulsingIds,
}: CaseQueueProps) {
  const cameraMap = new Map(cameras.map((c) => [c.camera_id, c]));
  const listRef = useRef<HTMLUListElement | null>(null);

  // Keep the selected row in view when J/K moves past the fold.
  useEffect(() => {
    if (!selectedId || !listRef.current) return;
    const el = listRef.current.querySelector<HTMLElement>(`[data-case="${CSS.escape(selectedId)}"]`);
    el?.scrollIntoView({ block: 'nearest' });
  }, [selectedId]);

  const emptyCopy = FILTERS.find((f) => f.id === filter)?.empty ?? 'No cases.';

  return (
    <section aria-label="Case queue" className="flex h-full min-h-0 flex-col bg-surface">
      <div className="border-b border-rule px-4 pt-3">
        <h2 className="text-section font-bold">Cases</h2>
        <div role="tablist" aria-label="Filter cases" className="mt-1.5 flex gap-4">
          {FILTERS.map((f) => {
            const active = f.id === filter;
            return (
              <button
                key={f.id}
                role="tab"
                type="button"
                aria-selected={active}
                onClick={() => onFilterChange(f.id)}
                className={`-mb-px flex items-baseline gap-1.5 border-b-[3px] pb-2 pt-1 text-body ${
                  active ? 'border-ink font-semibold text-ink' : 'border-transparent text-ink-muted hover:text-ink'
                }`}
              >
                {f.label}
                <span className={active ? 'text-ink' : 'text-ink-muted'}>{counts[f.id]}</span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto">
        {loading && !hasAnyCases ? (
          <div aria-busy="true">
            <StateMessage title="Loading cases from the CivicSweep server." className="m-3" />
            {[0, 1, 2, 3].map((i) => (
              <div key={i} aria-hidden="true" className="border-b border-rule border-l-4 border-l-rule px-4 py-3">
                <div className="h-3 w-2/3 bg-paper" />
                <div className="mt-2 h-3 w-1/3 bg-paper" />
              </div>
            ))}
          </div>
        ) : !hasAnyCases && loadFailed ? (
          <StateMessage
            tone="error"
            className="m-3"
            title="Cases can't load until the server responds."
            detail="Use Retry in the bar above once the CivicSweep server is running."
          />
        ) : !hasAnyCases ? (
          <StateMessage
            className="m-3"
            title="No cases yet."
            detail="New detections from the cameras appear here as they arrive."
          />
        ) : cases.length === 0 ? (
          <StateMessage className="m-3" title={emptyCopy} detail="Switch to All to see every case." />
        ) : (
          <ul ref={listRef}>
            {cases.map((inc) => {
              const cam = cameraMap.get(inc.camera_id);
              const stage = caseStage(inc);
              const selected = inc.event_id === selectedId;
              const closed = stage.stage === 'cleared' || stage.rejected;
              return (
                <li key={inc.event_id} data-case={inc.event_id}>
                  <button
                    type="button"
                    onClick={() => onSelect(inc.event_id)}
                    aria-current={selected ? 'true' : undefined}
                    className={`block w-full border-b border-rule border-l-4 px-4 py-2.5 text-left ${
                      closed ? 'border-l-rule' : SEVERITY_BORDER[inc.severity_tier]
                    } ${selected ? 'bg-wash shadow-[inset_0_0_0_1.5px_var(--color-ink)]' : 'hover:bg-wash'}`}
                  >
                    <div className="flex items-baseline justify-between gap-3">
                      <span className="truncate font-semibold text-ink">
                        {cam?.name ?? inc.camera_id}
                        {pulsingIds.has(inc.event_id) && <span className="ml-2 text-meta font-bold text-critical">New</span>}
                      </span>
                      <span className={`shrink-0 font-semibold ${closed ? 'text-ink-muted' : SEVERITY_TEXT[inc.severity_tier]}`}>
                        {Math.round(inc.severity_score)}
                      </span>
                    </div>
                    <div className="mt-1.5 flex items-center justify-between gap-3">
                      <IncidentPlate incident={inc} />
                      <span className="text-meta text-ink-muted">
                        {Number.isNaN(Date.parse(inc.detected_at)) ? 'Time unknown' : formatAge(inc.detected_at)}
                      </span>
                    </div>
                    <div className="mt-1 text-meta">
                      <span
                        className={
                          stage.stage === 'cleared'
                            ? 'font-semibold text-cleared'
                            : stage.stage === 'under_review' && !stage.rejected
                              ? 'font-semibold text-ink'
                              : 'text-ink-muted'
                        }
                      >
                        {stage.label}
                      </span>
                    </div>
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      <p className="hidden border-t border-rule px-4 py-2 text-meta text-ink-muted lg:flex lg:items-center lg:gap-1.5">
        <Kbd>J</Kbd>
        <Kbd>K</Kbd>
        <span>move between cases</span>
      </p>
    </section>
  );
}
