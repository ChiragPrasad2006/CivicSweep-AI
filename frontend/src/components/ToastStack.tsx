import { X } from 'lucide-react';
import type { ToastItem } from '../types';

/**
 * Info and success notes; they auto-dismiss upstream. Critical alerts never land here.
 * Sits bottom-left of the map column so it never covers the inspector's decision bar.
 */
export function ToastStack({ toasts, onDismiss }: { toasts: ToastItem[]; onDismiss: (id: string) => void }) {
  return (
    <div
      aria-live="polite"
      className="pointer-events-none fixed bottom-4 left-4 z-[1000] flex w-[340px] max-w-[calc(100vw-32px)] flex-col-reverse gap-2 md:left-[296px] xl:left-[316px] min-[1800px]:left-[356px]"
    >
      {toasts.map((t) => (
        <div
          key={t.id}
          className={`pointer-events-auto flex items-start gap-3 rounded-case border border-rule border-l-4 bg-surface px-3 py-2.5 shadow-[0_2px_8px_rgba(23,35,59,0.12)] ${
            t.tone === 'success' ? 'border-l-cleared' : 'border-l-ink'
          }`}
        >
          <div className="min-w-0 flex-1">
            <p className="font-semibold text-ink">{t.title}</p>
            <p className="text-ink-muted">{t.detail}</p>
          </div>
          <button
            type="button"
            onClick={() => onDismiss(t.id)}
            aria-label="Dismiss"
            className="rounded-case p-0.5 text-ink-muted hover:text-ink"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>
      ))}
    </div>
  );
}
