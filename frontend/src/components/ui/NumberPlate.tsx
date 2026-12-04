import type { Incident } from '../../types';
import { formatPlateParts, isCommercialVehicle } from '../../utils/caseStage';

type Size = 'sm' | 'lg';

interface NumberPlateProps {
  text: string | null | undefined;
  commercial?: boolean;
  size?: Size;
  /** Shown inside a dashed empty plate when there is no text. */
  emptyLabel?: string;
}

const SIZES: Record<Size, { plate: string; strip: string; text: string }> = {
  sm: { plate: 'h-[22px]', strip: 'w-[12px]', text: 'pl-1 pr-1.5 text-[13px] tracking-[0.06em]' },
  lg: { plate: 'h-[44px]', strip: 'w-[20px]', text: 'pl-2 pr-3 text-[22px] tracking-[0.08em]' },
};

/**
 * An Indian registration plate: ink border, bold letter-spaced groups, "IND" strip.
 * White for private vehicles, yellow for commercial ones.
 */
export function NumberPlate({ text, commercial = false, size = 'sm', emptyLabel = 'Unreadable' }: NumberPlateProps) {
  const s = SIZES[size];
  const parts = formatPlateParts(text);

  if (parts.length === 0) {
    return (
      <span
        className={`inline-flex items-center rounded-case border-[1.5px] border-dashed border-ink-muted bg-surface font-medium text-ink-muted ${s.plate} ${
          size === 'lg' ? 'px-3 text-body' : 'px-1.5 text-meta'
        }`}
      >
        {emptyLabel}
      </span>
    );
  }

  return (
    <span
      className={`inline-flex items-stretch overflow-hidden rounded-case border-[1.5px] border-ink font-bold text-ink ${s.plate} ${
        commercial ? 'bg-plate' : 'bg-surface'
      }`}
      aria-label={`Number plate ${parts.join(' ')}`}
    >
      {/* HSRP-style edge band with the chakra hologram mark; no text so nothing drops below 12px */}
      <span aria-hidden="true" className={`flex flex-col items-center justify-center border-r border-ink/30 ${s.strip}`}>
        <span className={`rounded-full border-[1.5px] border-ink ${size === 'lg' ? 'h-2.5 w-2.5' : 'h-1.5 w-1.5'}`} />
      </span>
      <span className={`flex items-center whitespace-nowrap ${s.text}`}>{parts.join(' ')}</span>
    </span>
  );
}

export function plateForIncident(inc: Pick<Incident, 'corrected_plate' | 'plate_text' | 'plate_status'>): {
  text: string | null;
  emptyLabel: string;
} {
  const text = inc.corrected_plate || inc.plate_text || null;
  const emptyLabel = inc.plate_status === 'pedestrian_no_vehicle' ? 'No vehicle' : 'Unreadable';
  return { text, emptyLabel };
}

export function IncidentPlate({
  incident,
  size = 'sm',
}: {
  incident: Pick<Incident, 'corrected_plate' | 'plate_text' | 'plate_status' | 'vehicle_class'>;
  size?: Size;
}) {
  const { text, emptyLabel } = plateForIncident(incident);
  return (
    <NumberPlate
      text={text}
      emptyLabel={emptyLabel}
      size={size}
      commercial={isCommercialVehicle(incident.vehicle_class)}
    />
  );
}
