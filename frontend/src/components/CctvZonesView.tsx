import { useState } from 'react';
import { resolveMediaUrl } from '../api/client';
import type { CameraZone, Incident } from '../types';
import { caseStage, formatAge } from '../utils/caseStage';
import { formatZoneType } from '../utils/format';
import { SEVERITY_BORDER, SeverityText, StateMessage } from './ui/primitives';

interface CctvZonesViewProps {
  cameras: CameraZone[];
  incidents: Incident[];
  loading: boolean;
  onInspectIncident: (eventId: string) => void;
}

const RANK = { critical: 0, medium: 1, low: 2 } as const;

function Snapshot({ incident, name }: { incident: Incident | undefined; name: string }) {
  const [failed, setFailed] = useState(false);
  const url = incident
    ? resolveMediaUrl(incident.media_urls?.masked_keyframes?.post_throw) ??
      resolveMediaUrl(incident.media_urls?.masked_keyframes?.mid_throw)
    : null;
  return (
    <div className="h-[54px] w-[96px] overflow-hidden rounded-case border border-rule bg-paper">
      {url && !failed ? (
        <img
          src={url}
          alt={`Latest masked frame from ${name}`}
          onError={() => setFailed(true)}
          className="h-full w-full object-cover"
        />
      ) : (
        <span className="flex h-full items-center justify-center text-meta text-ink-muted">
          {incident ? 'No frame' : 'Clear'}
        </span>
      )}
    </div>
  );
}

/** The camera register: one ruled row per camera, sorted by what needs attention. */
export function CctvZonesView({ cameras, incidents, loading, onInspectIncident }: CctvZonesViewProps) {
  const rows = cameras
    .map((cam) => {
      const zone = incidents.filter((i) => i.camera_id === cam.camera_id);
      const open = zone
        .filter((i) => i.cleanup_status !== 'resolved')
        .sort((a, b) => b.severity_score - a.severity_score);
      return { cam, open: open[0], openCount: open.length, total: zone.length };
    })
    .sort((a, b) => {
      if (a.open && !b.open) return -1;
      if (!a.open && b.open) return 1;
      if (a.open && b.open) {
        const t = RANK[a.open.severity_tier] - RANK[b.open.severity_tier];
        return t !== 0 ? t : b.open.severity_score - a.open.severity_score;
      }
      return a.cam.camera_id.localeCompare(b.cam.camera_id);
    });

  const withOpen = rows.filter((r) => r.open).length;

  return (
    <div className="mx-auto h-full max-w-[1440px] overflow-y-auto px-4 py-5">
      <div className="mb-4 max-w-[72ch]">
        <h2 className="text-title font-bold">CCTV zones</h2>
        <p className="text-ink-muted">
          {cameras.length} cameras. {withOpen === 0 ? 'None have' : `${withOpen} ${withOpen === 1 ? 'has' : 'have'}`} open
          cases. Zones with no open case are skipped by dynamic dispatch.
        </p>
      </div>

      {loading && cameras.length === 0 ? (
        <StateMessage title="Loading cameras from the CivicSweep server." />
      ) : cameras.length === 0 ? (
        <StateMessage
          title="No cameras registered."
          detail="Cameras come from the backend seed. Check that the server is running, then refresh."
        />
      ) : (
        <div className="overflow-hidden rounded-case border border-rule bg-surface">
          <table className="w-full text-body">
            <thead>
              <tr className="border-b border-rule text-left text-meta text-ink-muted">
                <th scope="col" className="hidden py-2 pl-4 pr-3 font-medium sm:table-cell">
                  <span className="sr-only">Snapshot</span>
                </th>
                <th scope="col" className="py-2 pr-3 font-medium">Camera</th>
                <th scope="col" className="hidden py-2 pr-3 font-medium lg:table-cell">Zone type</th>
                <th scope="col" className="hidden py-2 pr-3 text-right font-medium lg:table-cell">Env. risk</th>
                <th scope="col" className="hidden py-2 pr-3 text-right font-medium lg:table-cell">Obstruction</th>
                <th scope="col" className="py-2 pr-3 font-medium">Open case</th>
                <th scope="col" className="hidden py-2 pr-4 font-medium sm:table-cell">
                  <span className="sr-only">Action</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {rows.map(({ cam, open, openCount }) => {
                const stage = open ? caseStage(open) : null;
                return (
                  <tr
                    key={cam.camera_id}
                    className={`border-b border-rule last:border-b-0 ${open ? '' : 'text-ink-muted'}`}
                  >
                    <td
                      className={`hidden border-l-4 py-2.5 pl-3 pr-3 sm:table-cell ${open ? SEVERITY_BORDER[open.severity_tier] : 'border-l-transparent'}`}
                    >
                      <Snapshot incident={open} name={cam.name} />
                    </td>
                    {/* On phones the severity edge moves to the camera cell, since the snapshot is hidden */}
                    <td
                      className={`border-l-4 py-2.5 pl-3 pr-3 sm:border-l-0 sm:pl-0 ${open ? SEVERITY_BORDER[open.severity_tier] : 'border-l-transparent'}`}
                    >
                      <div className={`font-semibold ${open ? 'text-ink' : ''}`}>{cam.name}</div>
                      <div className="text-meta text-ink-muted">
                        {cam.camera_id}
                        <span className="lg:hidden">
                          , {formatZoneType(cam.zone_type).toLowerCase()}, env. risk {cam.default_env_risk}, obstruction{' '}
                          {cam.default_obstruction}
                        </span>
                      </div>
                    </td>
                    <td className="hidden py-2.5 pr-3 lg:table-cell">{formatZoneType(cam.zone_type)}</td>
                    <td className="hidden py-2.5 pr-3 text-right lg:table-cell">{cam.default_env_risk}</td>
                    <td className="hidden py-2.5 pr-3 text-right lg:table-cell">{cam.default_obstruction}</td>
                    <td className="py-2.5 pr-3">
                      {open && stage ? (
                        <>
                          <SeverityText tier={open.severity_tier} score={open.severity_score} />
                          <span className="ml-2 text-ink">{stage.label}</span>
                          <div className="text-meta text-ink-muted">
                            Detected {formatAge(open.detected_at)}
                            {openCount > 1 ? `, ${openCount - 1} more open` : ''}
                          </div>
                          {/* Phones: the action column is hidden, so the button sits here */}
                          <button
                            type="button"
                            className="btn mt-1.5 sm:hidden"
                            onClick={() => onInspectIncident(open.event_id)}
                          >
                            Open case
                          </button>
                        </>
                      ) : (
                        <span>No open case</span>
                      )}
                    </td>
                    <td className="hidden py-2.5 pr-4 text-right sm:table-cell">
                      {open && (
                        <button type="button" className="btn" onClick={() => onInspectIncident(open.event_id)}>
                          Open case
                        </button>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
