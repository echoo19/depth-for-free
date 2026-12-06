import { useEffect, useRef } from 'react';
import { baseline, control, data, type Model } from '../data';
import { count, fix, signed } from '../format';
import { href } from '../route';
import { ArchDiagram } from '../viz/ArchDiagram';
import { Dial } from '../viz/Dial';
import { DiffStrip } from '../viz/DiffStrip';
import { LineChart } from '../viz/LineChart';
import { Trace } from '../viz/Trace';

const SUITES = [
  ['humaneval', 'HumanEval'],
  ['mbpp', 'MBPP'],
] as const;

function ScoreCard({ m }: { m: Model }) {
  const vsBase = m.id === baseline.id ? null : m.score - baseline.score;
  return (
    <section className="card s4 hero-score">
      <h1 className="hero-name">
        {m.name}
        {m.tag ? <span className="tag">{m.tag}</span> : null}
      </h1>
      <div className="hero-num num">
        {fix(m.score)}
        <span className="unit">%</span>
      </div>
      <p className="hero-cap">of {data.tasks} tasks solved</p>
      <p className="hero-sub">
        {m.vsControl ? (
          <span className="chip">
            {signed(m.vsControl.diff)} <small>vs control</small>
          </span>
        ) : null}
        {vsBase != null ? (
          <span className="chip">
            {signed(vsBase)} <small>vs baseline</small>
          </span>
        ) : null}
      </p>
      <div className="grid-bars">
        {SUITES.map(([key, label]) => (
          <div className="gb-row" key={key}>
            <span>{label}</span>
            <div className="gb-bars">
              <div className="gb-bar">
                <div>
                  <i style={{ width: `${m.grid[key].single}%` }} />
                </div>
                <span>{fix(m.grid[key].single)}</span>
              </div>
              <div className="gb-bar agent">
                <div>
                  <i style={{ width: `${m.grid[key].agent}%` }} />
                </div>
                <span>{fix(m.grid[key].agent)}</span>
              </div>
            </div>
          </div>
        ))}
        <div className="legend">
          <span>
            <i />
            single shot
          </span>
          <span>
            <i className="on" />
            agent loop
          </span>
        </div>
      </div>
    </section>
  );
}

function SpeedCard({ m }: { m: Model }) {
  const ref = m.id === control.id ? baseline : control;
  const rel = (m.speed / ref.speed - 1) * 100;
  return (
    <section className="card s3 dial">
      <div className="card-head">
        <h2 className="card-title">Speed</h2>
      </div>
      <Dial value={m.speed} max={70} unit="tokens / s" mark={m.id === ref.id ? undefined : { value: ref.speed, label: ref.name.toLowerCase() }} />
      {m.id === ref.id ? null : (
        <p className="hero-sub">
          <span className="chip">
            {signed(rel, 0)}% <small>vs {ref.name.toLowerCase()}</small>
          </span>
        </p>
      )}
    </section>
  );
}

function Tiles({ m }: { m: Model }) {
  return (
    <div className="tiles s4">
      <section className="card tile">
        <div className="num">{m.layerPasses}</div>
        <span>layer passes per token</span>
      </section>
      <section className="card tile">
        <div className="num">{count(m.params)}</div>
        <span>trained parameters</span>
      </section>
      <section className="card tile">
        <div className="num">{fix(m.perplexity, 3)}</div>
        <span>perplexity, held-out code</span>
      </section>
    </div>
  );
}

function Passes({ m }: { m: Model }) {
  const top = 66;
  return (
    <section className="card s4 passes">
      <div className="card-head">
        <h2 className="card-title">Passes through the middle</h2>
      </div>
      <div className="pb">
        {m.passes!.map((p) => (
          <div key={p.passes} className={p.trained ? 'pb-col on' : 'pb-col'}>
            <span className="pb-val">{fix(p.score)}%</span>
            <div className="pb-bar" style={{ height: `${(p.score / top) * 100}%` }} />
            <span className="pb-x">
              {p.passes}
              {p.trained ? ', trained' : ''}
            </span>
          </div>
        ))}
      </div>
    </section>
  );
}

export function ModelView({ m, focus }: { m: Model; focus: 'trace' | null }) {
  const traceRef = useRef<HTMLElement>(null);
  useEffect(() => {
    // keep the current model's pill in view when the row of pills scrolls (narrow screens)
    document.querySelector('.pill[aria-current]')?.scrollIntoView({ inline: 'center', block: 'nearest' });
    if (focus === 'trace' && traceRef.current) traceRef.current.scrollIntoView({ block: 'start' });
    else window.scrollTo(0, 0);
  }, [m.id, focus]);
  const tr = m.training;
  const gate = tr?.gate ?? null;
  const gateSpan = m.passes ? 's8' : 's12';
  const mTok = (v: number) => `${fix(v, 0)}M tokens`;
  return (
    <main className="page">
      <nav className="bar" aria-label="Models">
        <a className="back" href={href()} aria-label="Back to the leaderboard">
          <svg width={18} height={18} viewBox="0 0 18 18" aria-hidden="true">
            <path d="M11 4L6 9l5 5" fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </a>
        <div className="pills">
          {data.models.map((x) => (
            <a key={x.id} className="pill" href={href(x.id)} aria-current={x.id === m.id ? 'page' : undefined}>
              {x.short}
            </a>
          ))}
        </div>
        {m.hub ? (
          <a className="hub" href={m.hub} target="_blank" rel="noopener noreferrer" aria-label={`${m.name} weights on Hugging Face, opens in a new tab`}>
            <span>Weights on Hugging Face</span>
            <svg width={14} height={14} viewBox="0 0 14 14" aria-hidden="true">
              <path d="M5 3h6v6M11 3L3.5 10.5" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </a>
        ) : null}
      </nav>
      <div className="bento">
        <ScoreCard m={m} />
        <section className="card s8">
          <div className="card-head">
            <h2 className="card-title">One token through {data.blocks.coda[1] + 1} layers</h2>
            <div className="legend">
              <span>
                <i className="on" />
                trained
              </span>
              <span>
                <i />
                frozen
              </span>
            </div>
          </div>
          <ArchDiagram m={m} />
        </section>

        <section className="card s5">
          <div className="card-head">
            <h2 className="card-title">Points vs control</h2>
            <div className="legend">
              <span>
                <i style={{ background: 'var(--band)', boxShadow: '0 0 0 1px var(--line-2)' }} />
                seed noise
              </span>
            </div>
          </div>
          <DiffStrip current={m} />
        </section>
        <SpeedCard m={m} />
        <Tiles m={m} />

                {tr && gate ? (
          <section className={`card ${gateSpan}`}>
            <div className="card-head">
              <h2 className="card-title">How far the gate opened</h2>
            </div>
            <LineChart
              x={tr.tokens}
              y={gate.mean}
              band={{ lo: gate.p25, hi: gate.p75 }}
              domain={[0, Math.max(0.2, ...gate.p75) * 1.05]}
              yFormat={(v) => fix(v, 2)}
              xFormat={mTok}
              label="Mean gate value over training tokens"
              tipLabel={(i) => (
                <>
                  <b>{fix(gate.mean[i]!, 3)}</b>
                  <span>
                    middle half {fix(gate.p25[i]!, 3)} to {fix(gate.p75[i]!, 3)}
                  </span>
                </>
              )}
            />
          </section>
        ) : null}
        {m.passes ? <Passes m={m} /> : null}

        {m.trace ? (
          <section className="card s12" ref={traceRef} id="trace">
            <Trace key={m.id} m={m} />
          </section>
        ) : null}
      </div>
    </main>
  );
}
