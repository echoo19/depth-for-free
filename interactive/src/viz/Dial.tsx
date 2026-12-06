import { fix } from '../format';
import { tip } from '../tip';

const W = 232;
const H = 148;
const CX = W / 2;
const CY = 122;
const R = 96;

/** A half-circle gauge from 0 to `max`, with a notch where the reference sits. */
export function Dial({ value, max, unit, mark }: { value: number; max: number; unit: string; mark?: { value: number; label: string } }) {
  const ang = (v: number) => Math.PI * (1 - Math.min(Math.max(v, 0), max) / max);
  const pt = (v: number, rad = R): [number, number] => [CX + rad * Math.cos(ang(v)), CY - rad * Math.sin(ang(v))];
  const arc = (a: number, b: number) => `M ${pt(a).join(' ')} A ${R} ${R} 0 0 1 ${pt(b).join(' ')}`;
  const ticks = [];
  for (let v = 0; v <= max; v += 10) ticks.push(v);
  return (
    <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${fix(value)} ${unit}`}>
      <path className="arc-track" d={arc(0, max)} />
      <path className="arc-val" d={arc(0, value)} {...tip(<b>{fix(value)} {unit}</b>)} />
      {ticks.map((v) => {
        const [x1, y1] = pt(v, R + 13);
        const [x2, y2] = pt(v, R + 17);
        return <line key={v} className="arc-tick" x1={x1} y1={y1} x2={x2} y2={y2} />;
      })}
      {mark ? (
        <g {...tip(<><b>{fix(mark.value)}</b><span>{mark.label}</span></>)}>
          <line className="arc-mark" x1={pt(mark.value, R - 10)[0]} y1={pt(mark.value, R - 10)[1]} x2={pt(mark.value, R + 10)[0]} y2={pt(mark.value, R + 10)[1]} />
          <line stroke="transparent" strokeWidth={14} x1={pt(mark.value, R - 12)[0]} y1={pt(mark.value, R - 12)[1]} x2={pt(mark.value, R + 12)[0]} y2={pt(mark.value, R + 12)[1]} />
        </g>
      ) : null}
      <text className="dial-num" x={CX} y={CY - 16} textAnchor="middle">
        {fix(value)}
      </text>
      <text x={CX} y={CY + 6} textAnchor="middle" style={{ fontSize: 12.5 }}>
        {unit}
      </text>
      <text x={pt(0)[0]} y={CY + 22} textAnchor="middle">
        0
      </text>
      <text x={pt(max)[0]} y={CY + 22} textAnchor="middle">
        {max}
      </text>
    </svg>
  );
}
