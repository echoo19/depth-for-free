import { data, type Model } from '../data';
import { range, signed } from '../format';
import { href } from '../route';
import { tip } from '../tip';
import { useWidth } from '../useWidth';

const ROW = 32;
const DOMAIN = 9;

/**
 * Every model's score minus the control's, in points, with its bootstrap interval. The shaded band
 * is how far two runs of the control itself differ, so a row that sits inside it is noise.
 */
export function DiffStrip({ current }: { current: Model }) {
  const [ref, W] = useWidth<HTMLDivElement>(420);
  const rows = data.models.filter((m) => m.vsControl).sort((a, b) => b.vsControl!.diff - a.vsControl!.diff);
  const left = W < 360 ? 84 : 104;
  const right = 44;
  const x = (v: number) => left + ((v + DOMAIN) / (2 * DOMAIN)) * (W - left - right);
  const H = rows.length * ROW + 30;
  const plotH = rows.length * ROW + 4;
  return (
    <div ref={ref}>
      <svg width={W} height={H} role="img" aria-label="Score difference from the control, in points">
        <rect
          className="ds-band"
          x={x(data.noise.lo)}
          y={0}
          width={x(data.noise.hi) - x(data.noise.lo)}
          height={plotH}
          rx={8}
          {...tip(
            <>
              <b>Seed noise</b>
              <span>control run 2 minus run 1, {range(data.noise.lo, data.noise.hi)}</span>
            </>,
          )}
        />
        <line className="ds-zero" x1={x(0)} x2={x(0)} y1={0} y2={plotH} />
        {rows.map((m, i) => {
          const v = m.vsControl!;
          const y = i * ROW + ROW / 2 + 2;
          return (
            <a key={m.id} href={href(m.id)} aria-label={`${m.name}, ${signed(v.diff)} points`}>
              <g
                className={m.id === current.id ? 'ds-row on' : 'ds-row'}
                {...tip(
                  <>
                    <b>{m.name} {signed(v.diff)}</b>
                    <span>
                      {range(v.lo, v.hi)}, {v.level}% interval{v.pair ? `, against ${v.pair}` : ''}
                    </span>
                  </>,
                )}
              >
                <rect x={0} y={y - ROW / 2} width={W} height={ROW} fill="transparent" />
                <text className="name" x={0} y={y} dy="0.36em">
                  {m.short}
                </text>
                <line x1={x(Math.max(v.lo, -DOMAIN))} x2={x(Math.min(v.hi, DOMAIN))} y1={y} y2={y} />
                <circle cx={x(v.diff)} cy={y} r={5.5} />
                <text className="val" x={W} y={y} dy="0.36em" textAnchor="end">
                  {signed(v.diff)}
                </text>
              </g>
            </a>
          );
        })}
        {[-5, 0, 5].map((t) => (
          <text key={t} x={x(t)} y={H - 4} textAnchor="middle">
            {t === 0 ? 'control' : signed(t, 0)}
          </text>
        ))}
      </svg>
    </div>
  );
}
