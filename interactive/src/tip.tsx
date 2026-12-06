import { useEffect, useState, type PointerEvent, type ReactNode } from 'react';

interface TipState {
  x: number;
  y: number;
  content: ReactNode;
}

let push: (t: TipState | null) => void = () => {};

/** One tooltip for the whole page; marks call `tip(...)` to fill it while hovered. */
export function TipLayer() {
  const [t, set] = useState<TipState | null>(null);
  useEffect(() => {
    push = set;
    return () => {
      push = () => {};
    };
  }, []);
  if (!t) return null;
  const x = Math.min(Math.max(t.x, 96), window.innerWidth - 96);
  const below = t.y < 72;
  return (
    <div className={below ? 'tip tip-below' : 'tip'} style={{ left: x, top: t.y }} role="status">
      {t.content}
    </div>
  );
}

export const showTip = (e: { clientX: number; clientY: number }, content: ReactNode) =>
  push({ x: e.clientX, y: e.clientY, content });
export const hideTip = () => push(null);

/** Props for a hoverable mark. */
export const tip = (content: ReactNode) => ({
  onPointerMove: (e: PointerEvent) => showTip(e, content),
  onPointerLeave: hideTip,
});
