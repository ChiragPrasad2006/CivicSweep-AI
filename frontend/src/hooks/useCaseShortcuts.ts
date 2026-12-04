import { useEffect, useRef } from 'react';

export interface CaseShortcutHandlers {
  onApprove?: () => void;
  onReject?: () => void;
  onClear?: () => void;
  onNext?: () => void;
  onPrevious?: () => void;
  onClose?: () => void;
}

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  const tag = target.tagName;
  if (tag === 'TEXTAREA' || tag === 'SELECT') return true;
  if (tag === 'INPUT') {
    const type = (target as HTMLInputElement).type;
    return !['checkbox', 'radio', 'button', 'submit', 'reset'].includes(type);
  }
  return false;
}

/**
 * Operator keyboard: A approve, R reject, C mark cleared, J/K next/previous case, Esc close.
 * Letter keys are ignored while typing in a field or with a modifier held; Esc in a field just blurs it.
 */
export function useCaseShortcuts(handlers: CaseShortcutHandlers): void {
  const ref = useRef(handlers);
  ref.current = handlers;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.repeat) return;
      const h = ref.current;

      if (e.key === 'Escape') {
        if (isTypingTarget(e.target)) {
          (e.target as HTMLElement).blur();
          return;
        }
        if (h.onClose) {
          e.preventDefault();
          h.onClose();
        }
        return;
      }

      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (isTypingTarget(e.target)) return;

      const map: Record<string, (() => void) | undefined> = {
        a: h.onApprove,
        r: h.onReject,
        c: h.onClear,
        j: h.onNext,
        k: h.onPrevious,
      };
      const fn = map[e.key.toLowerCase()];
      if (fn) {
        e.preventDefault();
        fn();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);
}
