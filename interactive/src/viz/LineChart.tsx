import { useState, type ReactNode } from 'react';
import { hideTip, showTip } from '../tip';
import { useWidth } from '../useWidth';

interface Props {
  x: number[];
  y: number[];
  band?: { lo: number[]; hi: number[] };
  /** a dashed horizontal reference */
  cap?: { value: number; label: string };
  domain?: [number, number];
  height?: number;
  yFormat: (v: number) => string;
  xFormat: (v: number) => string;
  tipLabel: (i: number) => ReactNode;
  label: string;
}

/** One series over training, with an optional spread band, three grid lines and a crosshair. */
export function LineChart({ x, y, band, cap, domain, height = 190, yFormat, xFormat, tipLabel, label }: Props) {
  const [ref, W] = useWidth<HTMLDivElement>(420);
  const [hover, setHover] = useState<number | null>(null);
  const left = 40;
  const right = 46;
  const top = 10;
  const bottom = 24;
  const all = band ? [...band.lo, ...band.hi, ...y] : y;
  let [lo, hi] = domain ?? [Math.min(...all), Math.max(...all)];
  if (!domain) {
    const pad = (hi - lo) * 0.12 || 0.01;
    lo -= pad;
    hi += pad;
  }
  if (cap && cap.value > hi) hi = cap.value * 1.08;
  const x0 = x[0]!;
  const x1 = x[x.length - 1]!;
  const px = (v: number) => left + ((v - x0) / (x1 - x0)) * (W - left - right);
  const py = (v: number) => top + (1 - (v - lo) / (hi - lo)) * (height - top - bottom);
  const path = (ys: number[]) => ys.map((v, i) => `${i ? 'L' : 'M'} ${px(x[i]!).toFixed(1)} ${py(v).toFixed(1)}`).join(' ');
  const area = band
    ? `${path(band.hi)} ${[...band.lo].reverse().map((v, k) => `L ${px(x[x.length - 1 - k]!).toFixed(1)} ${py(v).toFixed(1)}`).join(' ')} Z`
    : null;
  const grid = [0, 0.5, 1].map((t) => lo + t * (hi - lo));
  const last = y.length - 1;
  const onMove = (e: React.PointerEvent<SVGRectElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const t = (e.clientX - box.left) / box.width;
    const i = Math.min(last, Math.max(0, Math.round(t * last)));
    setHover(i);
    showTip({ clientX: e.clientX, clientY: box.top + (py(y[i]!) - top) }, tipLabel(i));
  };
  return (
    <div ref={ref}>
      <svg width={W} height={height} role="img" aria-label={label}>
        {grid.map((g) => (
          <g key={g}>
            <line className="lc-grid" x1={left} x2={W - right} y1={py(g)} y2={py(g)} />
            <text x={left - 8} y={py(g)} dy="0.36em" textAnchor="end">
              {yFormat(g)}
            </text>
          </g>
        ))}
        {cap ? (
          <>
            <line className="lc-cap" x1={left} x2={W - right} y1={py(cap.value)} y2={py(cap.value)} />
            <text x={left + 6} y={py(cap.value) - 6}>
              {cap.label}
            </text>
          </>
        ) : null}
        {area ? <path className="lc-band" d={area} /> : null}
        <path className="lc-line" d={path(y)} />
        {hover == null ? (
          <>
            <circle className="lc-dot" cx={px(x1)} cy={py(y[last]!)} r={4.5} />
            <text className="lc-end" x={px(x1) + 9} y={py(y[last]!)} dy="0.36em">
              {yFormat(y[last]!)}
            </text>
          </>
        ) : (
          <>
            <line className="lc-cross" x1={px(x[hover]!)} x2={px(x[hover]!)} y1={top} y2={height - bottom} />
            <circle className="lc-dot" cx={px(x[hover]!)} cy={py(y[hover]!)} r={4.5} />
          </>
        )}
        <text x={left} y={height - 4}>
          {xFormat(x0)}
        </text>
        <text x={W - right} y={height - 4} textAnchor="end">
          {xFormat(x1)}
        </text>
        <rect
          x={left}
          y={top}
          width={W - left - right}
          height={height - top - bottom}
          fill="transparent"
          onPointerMove={onMove}
          onPointerLeave={() => {
            setHover(null);
            hideTip();
          }}
        />
      </svg>
    </div>
  );
}
