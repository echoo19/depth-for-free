import { data, type Model } from '../data';
import { tip } from '../tip';
import { useWidth } from '../useWidth';


/**
 * The 28 layers as a row of pills in three groups. The trained (LoRA) layers are filled, a loop is
 * an arc over the middle block with the gate where the two passes mix, DCA-lite routing is the fan
 * of arcs under it, and a dot walks the path one token takes.
 */
export function ArchDiagram({ m }: { m: Model }) {
  const [ref, W] = useWidth<HTMLDivElement>(700);
  const { prelude, middle, coda } = data.blocks;
  const n = coda[1] + 1;
  const small = W < 520;
  const padX = 14;
  const groupGap = small ? 22 : 32;
  const gap = small ? 2 : 4;
  const pillW = (W - 2 * padX - 2 * groupGap - (n - 3) * gap) / n;
  const xs: number[] = [];
  for (let i = 0, x = padX; i < n; i++) {
    xs.push(x);
    x += pillW + (i === prelude[1] || i === middle[1] ? groupGap : gap);
  }
  const H = small ? 226 : 300;
  const y0 = small ? 76 : 92;
  const h = small ? 64 : 96;
  const fy = y0 + h / 2;
  const cx = (i: number) => xs[i]! + pillW / 2;
  const midL = xs[middle[0]]! - groupGap / 2;
  const midR = xs[middle[1]]! + pillW + groupGap / 2;
  const top = small ? 26 : 34;
  const rr = 16;
  const arc = `L ${midR} ${top + rr} Q ${midR} ${top} ${midR - rr} ${top} L ${midL + rr} ${top} Q ${midL} ${top} ${midL} ${top + rr} L ${midL} ${fy}`;
  const loopPath = `M ${midR} ${fy} ${arc}`;
  const flow = m.flags.loop ? `M 0 ${fy} L ${midR} ${fy} ${arc} L ${W} ${fy}` : `M 0 ${fy} L ${W} ${fy}`;
  const yb = y0 + h + 9;
  const routes: string[] = [];
  if (m.flags.dca) {
    for (let i = middle[0]; i <= middle[1]; i++) {
      for (let j = i + 1; j <= middle[1]; j++) {
        routes.push(`M ${cx(i)} ${yb} Q ${(cx(i) + cx(j)) / 2} ${yb + (small ? 10 : 14) + (j - i) * (small ? 8 : 11)} ${cx(j)} ${yb}`);
      }
    }
  }
  const group = (i: number) => (i <= prelude[1] ? 'Prelude' : i <= middle[1] ? 'Middle' : 'Coda');
  const labels: { name: string; span: [number, number] }[] = [
    { name: 'Prelude', span: prelude },
    { name: 'Middle', span: middle },
    { name: 'Coda', span: coda },
  ];
  const midX = (midL + midR) / 2;
  return (
    <div ref={ref}>
      <svg width={W} height={H} role="img" aria-label={`${m.name}: ${m.layerPasses} layer passes per token`}>
        <path className="flow" d={`M 0 ${fy} L ${W} ${fy}`} />
        {routes.map((d) => (
          <path key={d} className="route" d={d} />
        ))}
        {xs.map((x, i) => {
          const on = m.flags.lora && i >= middle[0] && i <= middle[1];
          return (
            <rect
              key={i}
              className={on ? 'layer on' : 'layer'}
              x={x}
              y={y0}
              width={pillW}
              height={h}
              rx={Math.min(8, pillW / 2)}
              {...tip(
                <>
                  <b>Layer {i}</b>
                  <span>{group(i)}, {on ? 'LoRA trained' : 'frozen'}</span>
                </>,
              )}
            />
          );
        })}
        {m.flags.loop ? (
          <>
            <path className="loop" d={loopPath} />
            <path className="loop" d={`M ${midX + 5} ${top - 5} L ${midX - 1} ${top} L ${midX + 5} ${top + 5}`} />
            <g transform={`translate(${midX + 30}, ${top})`}>
              <rect className="badge-bg" x={-15} y={-10} width={30} height={20} rx={10} />
              <text className="badge-text" textAnchor="middle" dy="0.36em">
                ×2
              </text>
            </g>
            <g {...tip(<><b>Gate</b><span>mixes the second pass back in, per token</span></>)}>
              <circle className="gate-node" cx={midR} cy={fy} r={10.5} />
              <text className="gate-text" x={midR} y={fy} textAnchor="middle" dy="0.36em">
                g
              </text>
            </g>
          </>
        ) : null}
        <circle key={flow} className="flow-dot" r={5.5}>
          <animateMotion dur={m.flags.loop ? '7s' : '5s'} repeatCount="indefinite" path={flow} />
        </circle>
        {labels.map(({ name, span }) => (
          <text
            key={name}
            className="arch-label"
            x={(xs[span[0]]! + xs[span[1]]! + pillW) / 2}
            y={H - 8}
            textAnchor="middle"
          >
            {name} <tspan>{span[1] - span[0] + 1}</tspan>
          </text>
        ))}
      </svg>
    </div>
  );
}

/** The same picture at icon size, for a leaderboard row. */
export function ArchGlyph({ m }: { m: Model }) {
  const on = m.flags.lora;
  return (
    <svg className="glyph" width={46} height={30} aria-hidden="true">
      <rect className="layer" x={0} y={12} width={12} height={9} rx={3} />
      <rect className={on ? 'layer on' : 'layer'} x={15} y={12} width={16} height={9} rx={3} />
      <rect className="layer" x={34} y={12} width={12} height={9} rx={3} />
      {m.flags.loop ? <path className="loop" strokeWidth={1.6} d="M 31 10 L 31 6 Q 31 3 28 3 L 18 3 Q 15 3 15 6 L 15 10" /> : null}
      {m.flags.dca ? (
        <>
          <path className="route" strokeOpacity={0.8} d="M 17 23 Q 23 31 29 23" />
          <path className="route" strokeOpacity={0.8} d="M 19 23 Q 23 28 27 23" />
        </>
      ) : null}
    </svg>
  );
}
