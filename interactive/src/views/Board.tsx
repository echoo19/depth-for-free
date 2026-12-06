import { control, data, ranked, type Model } from '../data';
import { fix, signed } from '../format';
import { href } from '../route';
import { tip } from '../tip';
import { useWidth } from '../useWidth';
import { ArchGlyph } from '../viz/ArchDiagram';

const LO = 54;
const HI = 63;
const TRACK_H = 72;
const maxSpeed = Math.max(...data.models.map((m) => m.speed));

/** One row's score on the shared axis: a dot at the mean, a soft span over its seeds, the control as a dashed line. */
function Track({ m, w }: { m: Model; w: number }) {
  const x = (v: number) => 6 + ((v - LO) / (HI - LO)) * (w - 12);
  const y = TRACK_H / 2;
  const lo = Math.min(...m.seeds);
  const hi = Math.max(...m.seeds);
  return (
    <svg width={w} height={TRACK_H} aria-hidden="true">
      <line className="track-base" x1={x(LO)} x2={x(HI)} y1={y} y2={y} />
      <line className="track-ref" x1={x(control.score)} x2={x(control.score)} y1={0} y2={TRACK_H} />
      {m.seeds.length > 1 ? <line className="track-span" x1={x(lo)} x2={x(hi)} y1={y} y2={y} /> : null}
      <circle className="track-dot" cx={x(m.score)} cy={y} r={6.5} />
    </svg>
  );
}

function Row({ m, rank, trackW }: { m: Model; rank: number; trackW: number }) {
  const seeds = m.seeds.length > 1 ? m.seeds.map((s) => fix(s)).join(' and ') : null;
  return (
    <a
      className="row board-grid"
      href={href(m.id)}
      aria-label={`${m.name}, ${fix(m.score)} percent solved`}
      {...tip(
        <>
          <b>{m.name} {fix(m.score)}%</b>
          <span>
            {seeds ? `seeds ${seeds}` : '1 run'}
            {m.vsControl?.pair ? `, compared with ${m.vsControl.pair}` : ''}
          </span>
        </>,
      )}
    >
      <span className="rank">{rank}</span>
      <span className="who">
        <ArchGlyph m={m} />
        <span className="who-text">
          <span className="who-name">{m.name}</span>
          {m.tag ? <span className="tag">{m.tag}</span> : null}
        </span>
      </span>
      <span className="col-track">
        <Track m={m} w={trackW} />
      </span>
      <span className="row-score num">
        {fix(m.score)}
        <span className="unit">%</span>
      </span>
      <span className="row-delta col-delta chip">{m.vsControl ? signed(m.vsControl.diff) : 'control'}</span>
      <span className="row-speed col-speed">
        <span className="meter">
          <i style={{ width: `${(m.speed / maxSpeed) * 100}%` }} />
        </span>
        {fix(m.speed, 0)} tok/s
      </span>
      <svg className="chev" width={18} height={18} viewBox="0 0 18 18" aria-hidden="true">
        <path d="M7 4l5 5-5 5" fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    </a>
  );
}

export function Board() {
  const [ref, trackW] = useWidth<HTMLSpanElement>(320);
  const x = (v: number) => 6 + ((v - LO) / (HI - LO)) * (trackW - 12);
  return (
    <main className="page">
      <header className="top">
        <div>
          <h1>Depth for free?</h1>
          <p>
            {data.base}, {data.tasks} coding tasks solved with a test-and-repair loop
          </p>
        </div>
        <div className="legend" aria-hidden="true">
          <span>
            <i className="dot" />
            mean
          </span>
          <span>
            <i className="span" />
            seeds
          </span>
          <span>
            <i className="line" />
            control
          </span>
        </div>
      </header>
      <section className="card board" aria-label="Leaderboard">
        <div className="board-head board-grid" aria-hidden="true">
          <span className="rank" />
          <span>Model</span>
          <span className="col-track" ref={ref} />
          <span className="r">Solved</span>
          <span className="r col-delta">vs control</span>
          <span className="col-speed">Speed</span>
          <span />
        </div>
        {ranked.map((m, i) => (
          <Row key={m.id} m={m} rank={i + 1} trackW={trackW} />
        ))}
        <div className="board-axis board-grid" aria-hidden="true">
          <span className="rank" />
          <span />
          <span className="col-track">
            <svg width={trackW} height={20}>
              {[55, 57, 59, 61, 63].map((t) => (
                <text key={t} x={x(t)} y={14} textAnchor="middle">
                  {t}%
                </text>
              ))}
            </svg>
          </span>
        </div>
      </section>
    </main>
  );
}
