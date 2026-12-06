import { useState } from 'react';
import type { Model } from '../data';
import { fix } from '../format';
import { tip } from '../tip';

type Kind = 'gate' | 'route';

/** Fixed colour scales, shared by every model, so a shut gate shows as blank and not as a stretched ramp. */
const SCALE: Record<Kind, number> = { gate: 0.2, route: 0.32 };
const TITLE: Record<Kind, string> = { gate: 'Gate per token', route: 'Routing per token' };
const STAT: Record<Kind, string> = { gate: 'mean gate', route: 'mean routing weight' };

/** Real held-out code, each token shaded by how far the gate opened or how hard routing pulled on it. */
export function Trace({ m }: { m: Model }) {
  const t = m.trace!;
  const kinds: Kind[] = [];
  if (t.gateMean != null) kinds.push('gate');
  if (t.routeMean != null) kinds.push('route');
  const [kindRaw, setKind] = useState<Kind>(kinds[0]!);
  const [n, setN] = useState(0);
  const kind = kinds.includes(kindRaw) ? kindRaw : kinds[0]!;
  const snip = t.snippets[n]!;
  const values = (kind === 'gate' ? snip.gate : snip.route)!;
  const mean = (kind === 'gate' ? t.gateMean : t.routeMean)!;
  return (
    <>
      <div className="trace-head">
        <h2 className="card-title">{TITLE[kind]}</h2>
        {kinds.length > 1 ? (
          <div className="seg" role="group" aria-label="Signal">
            {kinds.map((k) => (
              <button key={k} type="button" aria-pressed={k === kind} onClick={() => setKind(k)}>
                {k === 'gate' ? 'Gate' : 'Routing'}
              </button>
            ))}
          </div>
        ) : null}
        <div className="seg round" role="group" aria-label="Code sample">
          {t.snippets.map((_, i) => (
            <button key={i} type="button" aria-pressed={i === n} onClick={() => setN(i)}>
              {i + 1}
            </button>
          ))}
        </div>
        <span className="ramp">
          0 <i /> {fix(SCALE[kind], 2)}
        </span>
      </div>
      <div className="trace-body">
        <pre className="code">
          {snip.tokens.map((tok, i) => {
            const v = values[i]!;
            const a = Math.min(1, v / SCALE[kind]);
            return (
              <span
                key={i}
                className="tok"
                style={{ ['--a' as string]: a.toFixed(3) }}
                {...tip(
                  <>
                    <b>{fix(v, 3)}</b>
                    <span>{JSON.stringify(tok).slice(1, -1)}</span>
                  </>,
                )}
              >
                {tok}
              </span>
            );
          })}
        </pre>
        <div className="trace-stat">
          <div className="num">{fix(mean, 2)}</div>
          <p>{STAT[kind]}</p>
        </div>
      </div>
    </>
  );
}
