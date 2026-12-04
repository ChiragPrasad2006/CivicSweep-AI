import { Check, X } from 'lucide-react';
import { STAGES, stageIndex, type CaseStageInfo } from '../../utils/caseStage';

/**
 * Detected → Under review → Dispatched → Cleared, drawn on a single rule.
 * Done steps are filled ink squares, the current one is outlined, future ones are hollow rule.
 */
export function LifecycleStepper({ info }: { info: CaseStageInfo }) {
  const current = stageIndex(info.stage);
  const cleared = info.stage === 'cleared';

  return (
    <ol className="grid grid-cols-4" aria-label="Case lifecycle">
      {STAGES.map((step, i) => {
        const done = i < current || (cleared && i === current);
        const isCurrent = i === current && !cleared;
        const rejectedHere = info.rejected && isCurrent;
        const label = rejectedHere ? 'Rejected' : step.label;
        const lineDone = i < current;

        return (
          <li
            key={step.id}
            className="relative flex flex-col items-start"
            aria-current={isCurrent ? 'step' : undefined}
          >
            {/* connector to the next step */}
            {i < STAGES.length - 1 && (
              <span
                aria-hidden="true"
                className={`absolute left-[18px] right-0 top-[8px] h-[2px] ${
                  lineDone ? 'bg-ink' : 'bg-rule'
                } ${info.rejected && i >= current ? 'opacity-40' : ''}`}
              />
            )}
            <span
              aria-hidden="true"
              className={`relative z-10 flex h-[18px] w-[18px] items-center justify-center rounded-case ${
                step.id === 'cleared' && done
                  ? 'bg-cleared text-surface'
                  : done
                    ? 'bg-ink text-surface'
                    : rejectedHere
                      ? 'border-2 border-ink bg-surface text-ink'
                      : isCurrent
                        ? 'border-2 border-ink bg-surface'
                        : 'border-2 border-rule bg-surface'
              }`}
            >
              {done && <Check className="h-3 w-3" strokeWidth={3} />}
              {rejectedHere && <X className="h-3 w-3" strokeWidth={3} />}
              {isCurrent && !rejectedHere && <span className="h-1.5 w-1.5 bg-ink" />}
            </span>
            <span
              className={`mt-1.5 pr-2 text-meta ${
                isCurrent ? 'font-bold text-ink' : done ? 'font-medium text-ink' : 'text-ink-muted'
              } ${step.id === 'cleared' && done ? 'text-cleared' : ''}`}
            >
              {label}
              <span className="sr-only">{done ? ', done' : isCurrent ? ', current step' : ', not yet'}</span>
            </span>
          </li>
        );
      })}
    </ol>
  );
}
