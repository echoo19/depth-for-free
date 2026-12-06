/**
 * Writes src/data.json: the few numbers and series the interactive shows, taken from the results
 * site's exported data (../site/public/data, written by `python -m site_data.release`).
 * Nothing is computed here beyond rounding, unit changes (fractions to percent) and plain means
 * that the comments name. If the source folder is missing the existing src/data.json is kept.
 */
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const SRC = join(import.meta.dirname, '..', '..', 'site', 'public', 'data');
const OUT = join(import.meta.dirname, '..', 'src', 'data.json');

if (!existsSync(join(SRC, 'index.json'))) {
  console.log('[data] source not found, keeping src/data.json');
  process.exit(0);
}

const read = (p) => JSON.parse(readFileSync(join(SRC, p), 'utf8'));
const r = (x, d = 2) => (x == null || !Number.isFinite(x) ? null : Number(x.toFixed(d)));
// 4 decimals, so a value like -0.950119 still rounds to -1.0 on screen, as the reports print it
const pct = (x) => r(x * 100, 4);
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

const IDS = ['A', 'B', 'C', 'D', 'E', 'C_gate_only'];
const NAMES = { A: 'Baseline', B: 'Control', C: 'Loop', D: 'DCA-lite', E: 'Loop + DCA', C_gate_only: 'Loop, gate only' };
const SHORT = { A: 'Baseline', B: 'Control', C: 'Loop', D: 'DCA-lite', E: 'Loop + DCA', C_gate_only: 'Gate only' };
const TAGS = { A: 'untrained', C_gate_only: '1 seed' };
/** Held-out code snippets shown in the per-token view: the same three for every model. */
const SNIPPETS = [9, 5, 14];
/** Every k-th logged point of the training curves (391 points per run in the source). */
const CURVE_STEP = 2;

const index = read('index.json');
const downloads = read('downloads.json');
const extras = read('extras.json');
const files = Object.fromEntries(IDS.map((id) => [id, read(`models/${id}.json`)]));

const hub = Object.fromEntries(
  downloads.releases.filter((x) => x.hub_url && x.uploaded).map((x) => [x.model, x.hub_url]),
);

/** `pair` names the control run when the comparison used one seed of it and not its mean over seeds. */
function interval(v) {
  if (!v) return null;
  const one = v.seeds_baseline?.length === 1 && Object.keys(files.B.summary.headline.per_seed).length > 1;
  return {
    diff: pct(v.diff),
    lo: pct(v.lo),
    hi: pct(v.hi),
    level: r(v.level * 100, 1),
    pair: one ? `control seed ${v.seeds_baseline[0]}` : null,
  };
}

/** A against the control is the control's own comparison against A with the sign turned. */
function vsControl(id) {
  if (id === 'B') return null;
  if (id === 'A') {
    const v = files.B.summary.vs_baseline_A;
    return { diff: pct(-v.diff), lo: pct(-v.hi), hi: pct(-v.lo), level: r(v.level * 100, 1), pair: null };
  }
  return interval(files[id].summary.vs_control);
}

function training(id) {
  const run = files[id].training?.seeds?.['0'];
  const c = run?.curves;
  if (!c) return null;
  const keep = (xs) => xs.filter((_, i) => i % CURVE_STEP === CURVE_STEP - 1 || i === xs.length - 1);
  const s = c.series;
  const out = {
    tokens: keep(c.tokens).map((t) => r(t / 1e6, 2)),
    loss: keep(s.running_loss.mean).map((v) => r(v, 4)),
    gate: null,
  };
  if (s.gate_mean) {
    out.gate = {
      mean: keep(s.gate_mean.mean).map((v) => r(v, 4)),
      p25: keep(s.gate_p25.mean).map((v) => r(v, 4)),
      p75: keep(s.gate_p75.mean).map((v) => r(v, 4)),
      final: r(run.final_stats.gate_mean, 4),
      cap: r(run.final_stats.alpha, 4),
    };
  }
  return out;
}

/** Pooled agent loop score for 1, 2 and 3 passes of the middle block, mean of seeds 0 and 1. */
function passes(id) {
  const third = { C: 'k3_anchored', E: 'k3_anchored_shift' }[id];
  if (!third) return null;
  const runs = extras.experiments.pass_sweep.data.runs.filter((x) => x.model === id);
  const of = (name) => pct(mean(runs.map((x) => x.variants.find((v) => v.name === name).run.pooled.agent)));
  return [
    { passes: 1, score: of('k1'), trained: false },
    { passes: 2, score: of('k2'), trained: true },
    { passes: 3, score: of(third), trained: false },
  ];
}

function trace(id) {
  if (!files[id].traces?.length) return null;
  const t = read(`traces/${id}_seed0.json`);
  const snippets = SNIPPETS.map((sid) => {
    const s = t.snippets.find((x) => Number(x.id) === sid);
    return {
      tokens: s.tokens,
      // gate value per token, as stored (value x 1000)
      gate: t.has_gate ? s.gate.map((g) => r(g / t.scale, 3)) : null,
      // routing strength per token: mean |weight| over the calls that have a history (the first has none)
      route: t.has_dca ? s.dca_abs.map((row) => r(mean(row.slice(1)) / t.scale, 3)) : null,
    };
  });
  return {
    gateMean: t.has_gate ? r(t.gate_stats.mean, 4) : null,
    routeMean: t.has_dca ? r(mean(t.dca_call_mean_abs.slice(1)) / t.scale, 4) : null,
    nTokens: t.n_tokens,
    snippets,
  };
}

const models = IDS.map((id) => {
  const s = files[id].summary;
  const seeds = Object.values(s.headline.per_seed).map(pct);
  const grid = (suite) => ({ single: pct(s.scores[suite].single.mean), agent: pct(s.scores[suite].agent.mean) });
  return {
    id,
    name: NAMES[id],
    short: SHORT[id],
    tag: TAGS[id] ?? null,
    flags: { loop: s.flags.loop, gate: s.flags.gate, dca: s.flags.dca, lora: s.flags.lora },
    score: pct(s.headline.mean),
    seeds,
    grid: { humaneval: grid('humaneval'), mbpp: grid('mbpp_test') },
    vsControl: vsControl(id),
    speed: r(s.speed.tokens_per_sec.mean, 1),
    layerPasses: s.layer_passes,
    params: s.added_params,
    perplexity: r(s.perplexity.clean.mean, 3),
    hub: hub[id] ?? null,
    training: training(id),
    passes: passes(id),
    trace: trace(id),
  };
});

const nf = index.noise_floor.primary_level;
const out = {
  generated_from: index.provenance.data_last_modified,
  base: 'Qwen2.5-Coder 1.5B',
  tasks: index.suites.filter((s) => s.id !== 'pooled').reduce((n, s) => n + (['humaneval', 'mbpp_test'].includes(s.id) ? s.n_tasks : 0), 0),
  blocks: files.A.architecture.block_split,
  noise: { lo: pct(nf.lo), hi: pct(nf.hi), level: r(nf.level * 100, 1) },
  control: 'B',
  models,
};

writeFileSync(OUT, JSON.stringify(out) + '\n');
console.log(`[data] ${models.length} models -> src/data.json (${(JSON.stringify(out).length / 1024).toFixed(1)} kB)`);
