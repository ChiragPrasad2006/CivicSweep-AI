import { useEffect, useState, type ReactNode } from 'react';
import { EyeOff } from 'lucide-react';
import { resolveMediaUrl } from '../../api/client';
import type { Incident } from '../../types';
import { formatPlateParts, isCommercialVehicle } from '../../utils/caseStage';
import { formatZoneType } from '../../utils/format';
import { NumberPlate, plateForIncident } from '../ui/NumberPlate';
import { SeverityText } from '../ui/primitives';

export function Section({ title, aside, children }: { title: string; aside?: ReactNode; children: ReactNode }) {
  return (
    <section className="border-b border-rule px-4 py-3.5">
      <div className="mb-2.5 flex items-baseline justify-between gap-3">
        <h3 className="text-section font-semibold">{title}</h3>
        {aside && <div className="text-meta text-ink-muted">{aside}</div>}
      </div>
      {children}
    </section>
  );
}

/* ── Severity ─────────────────────────────────────────────────── */
export function SeverityBreakdown({ incident }: { incident: Incident }) {
  const duration = Math.min(100, ((incident.duration_hours ?? 0) / 12) * 100);
  const rows = [
    { label: 'Accumulation', value: incident.accumulation_pct, note: `${incident.accumulation_pct.toFixed(0)}% of frame` },
    { label: 'Duration', value: duration, note: `${incident.duration_hours.toFixed(1)} h on site` },
    { label: 'Environmental risk', value: incident.env_risk, note: '' },
    { label: 'Obstruction', value: incident.obstruction, note: '' },
  ];
  return (
    <Section
      title="Severity"
      aside={<span>Est. {incident.estimated_waste_kg.toFixed(0)} kg of waste</span>}
    >
      <p className="mb-2.5 text-body">
        <SeverityText tier={incident.severity_tier} /> <span className="font-semibold">{incident.severity_score.toFixed(1)}</span>
        <span className="text-ink-muted"> out of 100</span>
      </p>
      <table className="w-full text-body">
        <tbody>
          {rows.map((r) => (
            <tr key={r.label} className="align-middle">
              <th scope="row" className="w-[42%] py-1 pr-3 text-left font-normal text-ink-muted">
                {r.label}
              </th>
              <td className="py-1">
                <div className="h-1.5 w-full bg-paper" aria-hidden="true">
                  <div className="h-full bg-ink" style={{ width: `${Math.max(0, Math.min(100, r.value))}%` }} />
                </div>
              </td>
              <td className="w-10 py-1 pl-3 text-right font-semibold">{r.value.toFixed(0)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Section>
  );
}

/* ── Evidence ─────────────────────────────────────────────────── */
const FRAMES = [
  { key: 'pre_throw', label: 'Before' },
  { key: 'mid_throw', label: 'During' },
  { key: 'post_throw', label: 'After' },
] as const;

export function EvidencePanel({ incident }: { incident: Incident }) {
  const media = incident.media_urls;
  const [failed, setFailed] = useState<Record<string, boolean>>({});
  // 'missing': no file on the server. 'unplayable': the file exists but the browser can't decode it.
  const [clipState, setClipState] = useState<'ok' | 'missing' | 'unplayable'>('ok');
  const clipUrl = resolveMediaUrl(media?.clip) ?? `/media/incidents/${incident.event_id}/clip_buffer.mp4`;
  useEffect(() => {
    setFailed({});
    setClipState('ok');
  }, [incident.event_id, clipUrl]);
  const onClipError = () => {
    fetch(clipUrl, { method: 'HEAD' })
      .then((r) => setClipState(r.ok ? 'unplayable' : 'missing'))
      .catch(() => setClipState('missing'));
  };

  return (
    <Section
      title="Evidence"
      aside={
        <span className="inline-flex items-center gap-1.5">
          <EyeOff className="h-3.5 w-3.5" aria-hidden="true" />
          Faces and other plates masked
        </span>
      }
    >
      <div className="grid grid-cols-3 gap-2">
        {FRAMES.map((f) => {
          const url = resolveMediaUrl(media?.masked_keyframes?.[f.key]);
          const ok = url && !failed[f.key];
          return (
            <figure key={f.key} className="m-0">
              <div className="aspect-[4/3] overflow-hidden rounded-case border border-rule bg-paper">
                {ok ? (
                  <img
                    src={url}
                    alt={`${f.label} the throw, masked keyframe`}
                    onError={() => setFailed((p) => ({ ...p, [f.key]: true }))}
                    className="h-full w-full object-cover"
                  />
                ) : (
                  <div className="flex h-full items-center justify-center px-2 text-center text-meta text-ink-muted">
                    Keyframe not recorded
                  </div>
                )}
              </div>
              <figcaption className="mt-1 text-meta text-ink-muted">{f.label}</figcaption>
            </figure>
          );
        })}
      </div>

      <div className="mt-3">
        {clipState === 'ok' ? (
          <video
            key={clipUrl}
            src={clipUrl}
            controls
            muted
            loop
            preload="metadata"
            onError={onClipError}
            className="aspect-video w-full rounded-case border border-rule bg-ink"
            aria-label="Event clip"
          />
        ) : clipState === 'unplayable' ? (
          <p className="rounded-case border border-dashed border-rule px-3 py-3">
            <span className="text-ink">The clip is recorded but this browser can't play its format.</span>{' '}
            <a href={clipUrl} download className="font-semibold text-ink underline underline-offset-2">
              Download the clip
            </a>
          </p>
        ) : (
          <p className="rounded-case border border-dashed border-rule px-3 py-3 text-ink-muted">
            Clip not available for this case.
          </p>
        )}
      </div>

      <dl className="mt-3 grid grid-cols-3 gap-x-3 text-body">
        <div>
          <dt className="text-meta text-ink-muted">Trigger</dt>
          <dd className="m-0">{formatZoneType(incident.trigger_path ?? 'unknown')}</dd>
        </div>
        <div>
          <dt className="text-meta text-ink-muted">Vehicle</dt>
          <dd className="m-0">{incident.vehicle_class ? formatZoneType(incident.vehicle_class) : 'None'}</dd>
        </div>
        <div>
          <dt className="text-meta text-ink-muted">Waste</dt>
          <dd className="m-0">{formatZoneType(incident.waste_class ?? 'garbage_bag')}</dd>
        </div>
      </dl>
    </Section>
  );
}

/* ── Plate ────────────────────────────────────────────────────── */
interface PlatePanelProps {
  incident: Incident;
  plate: string;
  onPlateChange: (v: string) => void;
  notes: string;
  onNotesChange: (v: string) => void;
  editable: boolean;
}

export function PlatePanel({ incident, plate, onPlateChange, notes, onNotesChange, editable }: PlatePanelProps) {
  const [cropFailed, setCropFailed] = useState(false);
  const cropUrl = resolveMediaUrl(incident.media_urls?.best_plate_crop);
  useEffect(() => {
    setCropFailed(false);
  }, [cropUrl]);
  const ocr = Math.round((incident.ocr_confidence ?? 0) * 100);
  const { emptyLabel } = plateForIncident(incident);
  const commercial = isCommercialVehicle(incident.vehicle_class);
  const corrected = plate.trim() !== '' && plate.trim() !== (incident.plate_text ?? '');
  const readStatus =
    incident.plate_status === 'pedestrian_no_vehicle'
      ? 'No vehicle involved'
      : incident.plate_text
        ? `Read by OCR at ${ocr}% confidence`
        : 'OCR could not read a plate';

  return (
    <Section title="Offender plate" aside={readStatus}>
      <div className="flex flex-wrap items-center gap-4">
        <NumberPlate
          text={plate || null}
          commercial={commercial}
          size="lg"
          emptyLabel={emptyLabel}
        />
        <div className="h-[44px] min-w-[96px] flex-1 overflow-hidden rounded-case border border-rule bg-paper">
          {cropUrl && !cropFailed ? (
            <img
              src={cropUrl}
              alt="Best plate crop from the camera"
              onError={() => setCropFailed(true)}
              className="h-full w-full object-contain"
            />
          ) : (
            <p className="flex h-full items-center px-2.5 text-meta text-ink-muted">No plate crop captured</p>
          )}
        </div>
      </div>
      {corrected && (
        <p className="mt-1.5 text-meta text-ink-muted">
          Corrected from {incident.plate_text ? formatPlateParts(incident.plate_text).join(' ') : 'an unreadable plate'}.
        </p>
      )}

      {editable && (
        <div className="mt-3 grid gap-3">
          <label className="block">
            <span className="mb-1 block text-meta font-medium text-ink">Plate number (correct it if the read is wrong)</span>
            <input
              type="text"
              value={plate}
              onChange={(e) => onPlateChange(e.target.value.toUpperCase())}
              placeholder="Type the plate, e.g. KA01AB1234"
              autoComplete="off"
              spellCheck={false}
              className="field font-bold tracking-[0.08em] placeholder:font-normal placeholder:tracking-normal"
            />
          </label>
          <label className="block">
            <span className="mb-1 block text-meta font-medium text-ink">Notes for the record</span>
            <input
              type="text"
              value={notes}
              onChange={(e) => onNotesChange(e.target.value)}
              placeholder="Optional"
              className="field"
            />
          </label>
        </div>
      )}
      {!editable && incident.verify_notes && (
        <p className="mt-3 text-body">
          <span className="text-ink-muted">Notes: </span>
          {incident.verify_notes}
        </p>
      )}
    </Section>
  );
}
