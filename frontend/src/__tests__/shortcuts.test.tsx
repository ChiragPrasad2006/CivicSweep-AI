import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render } from '@testing-library/react';
import { useCaseShortcuts, type CaseShortcutHandlers } from '../hooks/useCaseShortcuts';

function Harness(props: CaseShortcutHandlers) {
  useCaseShortcuts(props);
  return (
    <div>
      <input aria-label="plate" />
      <input aria-label="flag" type="checkbox" />
    </div>
  );
}

function setup() {
  const h = {
    onApprove: vi.fn(),
    onReject: vi.fn(),
    onClear: vi.fn(),
    onNext: vi.fn(),
    onPrevious: vi.fn(),
    onClose: vi.fn(),
  };
  const utils = render(<Harness {...h} />);
  return { h, ...utils };
}

describe('useCaseShortcuts', () => {
  it('fires A/R/C/J/K/Esc on the window', () => {
    const { h } = setup();
    for (const key of ['a', 'r', 'c', 'j', 'k', 'Escape']) fireEvent.keyDown(window, { key });
    expect(h.onApprove).toHaveBeenCalledTimes(1);
    expect(h.onReject).toHaveBeenCalledTimes(1);
    expect(h.onClear).toHaveBeenCalledTimes(1);
    expect(h.onNext).toHaveBeenCalledTimes(1);
    expect(h.onPrevious).toHaveBeenCalledTimes(1);
    expect(h.onClose).toHaveBeenCalledTimes(1);
  });

  it('ignores letters typed into a text field and modified keys', () => {
    const { h, getByLabelText } = setup();
    const input = getByLabelText('plate');
    fireEvent.keyDown(input, { key: 'a' });
    fireEvent.keyDown(input, { key: 'r' });
    fireEvent.keyDown(window, { key: 'a', ctrlKey: true });
    expect(h.onApprove).not.toHaveBeenCalled();
    expect(h.onReject).not.toHaveBeenCalled();
  });

  it('still works when a checkbox has focus', () => {
    const { h, getByLabelText } = setup();
    fireEvent.keyDown(getByLabelText('flag'), { key: 'j' });
    expect(h.onNext).toHaveBeenCalledTimes(1);
  });

  it('Esc inside a field only leaves the field', () => {
    const { h, getByLabelText } = setup();
    fireEvent.keyDown(getByLabelText('plate'), { key: 'Escape' });
    expect(h.onClose).not.toHaveBeenCalled();
  });
});
