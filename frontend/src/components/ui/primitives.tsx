import type { ReactNode } from 'react';
import type { SeverityTier } from '../../types';
import { severityLabel } from '../../utils/caseStage';

export const SEVERITY_BORDER: Record<SeverityTier, string> = {
  critical: 'border-l-critical',
  medium: 'border-l-medium',
  low: 'border-l-low',
};

export const SEVERITY_FILL: Record<SeverityTier, string> = {
  critical: 'bg-critical',
  medium: 'bg-medium',
  low: 'bg-low',
};

/** Text colour for severity words. Medium uses the darker ink for AA. */
export const SEVERITY_TEXT: Record<SeverityTier, string> = {
  critical: 'text-critical',
  medium: 'text-medium-ink',
  low: 'text-ink-muted',
};

export function SeveritySquare({ tier, className = '' }: { tier: SeverityTier; className?: string }) {
  return <span aria-hidden="true" className={`inline-block h-2.5 w-2.5 shrink-0 ${SEVERITY_FILL[tier]} ${className}`} />;
}

/** "Critical 82": the word carries the meaning, the colour reinforces it. */
export function SeverityText({ tier, score }: { tier: SeverityTier; score?: number }) {
  return (
    <span className={`font-semibold ${SEVERITY_TEXT[tier]}`}>
      {severityLabel(tier)}
      {score !== undefined && <span className="ml-1">{Math.round(score)}</span>}
    </span>
  );
}

export function Kbd({ children }: { children: ReactNode }) {
  return (
    <kbd className="kbd" aria-hidden="true">
      {children}
    </kbd>
  );
}

interface StateMessageProps {
  title: string;
  detail?: ReactNode;
  action?: ReactNode;
  tone?: 'neutral' | 'error';
  className?: string;
}

/** Loading, empty and error copy: a plain statement plus what to do next. */
export function StateMessage({ title, detail, action, tone = 'neutral', className = '' }: StateMessageProps) {
  return (
    <div
      role={tone === 'error' ? 'alert' : 'status'}
      className={`border-l-2 px-4 py-3 ${tone === 'error' ? 'border-l-critical' : 'border-l-rule'} ${className}`}
    >
      <p className="font-semibold text-ink">{title}</p>
      {detail && <p className="mt-0.5 text-ink-muted">{detail}</p>}
      {action && <div className="mt-2">{action}</div>}
    </div>
  );
}
