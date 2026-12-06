import { describe, expect, it } from 'vitest';
import { byId, control, data, ranked } from '../src/data';
import { count, fix, range, signed } from '../src/format';
import { href, parse } from '../src/route';

describe('data', () => {
  it('holds the six models with the published scores', () => {
    expect(data.models.map((m) => m.id)).toEqual(['A', 'B', 'C', 'D', 'E', 'C_gate_only']);
    const score = (id: string) => fix(byId(id)!.score);
    expect([score('A'), score('B'), score('C'), score('D'), score('E'), score('C_gate_only')]).toEqual([
      '60.6', '58.1', '57.1', '55.9', '57.0', '61.3',
    ]);
    expect(data.tasks).toBe(421);
    expect(control.id).toBe('B');
    expect(ranked[0]!.id).toBe('C_gate_only');
  });

  it('gives every model but the control a difference whose interval contains it', () => {
    for (const m of data.models) {
      if (m.id === 'B') {
        expect(m.vsControl).toBeNull();
        continue;
      }
      const v = m.vsControl!;
      expect(v.lo).toBeLessThanOrEqual(v.diff);
      expect(v.hi).toBeGreaterThanOrEqual(v.diff);
      // a one-seed model is paired with the control's same seed, the others with its mean
      const ref = v.pair ? control.seeds[Number(v.pair.split(' ').pop())]! : control.score;
      expect(v.diff).toBeCloseTo(m.score - ref, 1);
    }
    // RESULTS.md: C -1.0 [-3.0, +1.1], D -2.1 [-5.3, +1.0], E -1.1 [-3.4, +1.2]
    const shown = (id: string) => { const v = byId(id)!.vsControl!; return `${signed(v.diff)} [${signed(v.lo)}, ${signed(v.hi)}]`; };
    expect(shown('C')).toBe('−1.0 [−3.0, +1.1]');
    expect(shown('E')).toBe('−1.1 [−3.4, +1.2]');
    expect(shown('D')).toBe('−2.1 [−5.3, +1.0]');
  });

  it('links only the four public Hugging Face repos', () => {
    const hubs = data.models.filter((m) => m.hub).map((m) => m.id);
    expect(hubs).toEqual(['B', 'C', 'D', 'E']);
    for (const m of data.models) if (m.hub) expect(m.hub).toMatch(/^https:\/\/huggingface\.co\/jke-kang\/depth-for-free-[A-E]-[a-z-]+-seed0$/);
  });

  it('keeps per-token values the same length as the tokens', () => {
    for (const m of data.models) {
      for (const s of m.trace?.snippets ?? []) {
        if (s.gate) expect(s.gate.length).toBe(s.tokens.length);
        if (s.route) expect(s.route.length).toBe(s.tokens.length);
      }
    }
    expect(byId('C')!.trace!.routeMean).toBeNull();
    expect(byId('D')!.trace!.gateMean).toBeNull();
    expect(byId('E')!.trace!.gateMean).toBeLessThan(0.001);
  });

  it('has no en or em dash in any text it shows', () => {
    expect(JSON.stringify(data.models.map((m) => [m.name, m.short, m.tag]))).not.toMatch(/[–—]/);
  });
});

describe('route', () => {
  it('parses the two screens and the old deep links', () => {
    expect(parse('')).toEqual({ view: 'board' });
    expect(parse('#/')).toEqual({ view: 'board' });
    expect(parse('#/model/C')).toEqual({ view: 'model', id: 'C', focus: null });
    expect(parse('#/model/C/traces')).toEqual({ view: 'model', id: 'C', focus: 'trace' });
    expect(parse('#/model/C?at=traces')).toEqual({ view: 'model', id: 'C', focus: 'trace' });
    expect(parse('#/model/C_gate_only')).toEqual({ view: 'model', id: 'C_gate_only', focus: null });
    expect(parse('#/model/nope')).toEqual({ view: 'board' });
    expect(parse('#/tasks')).toEqual({ view: 'board' });
    expect(parse(href('E'))).toEqual({ view: 'model', id: 'E', focus: null });
  });
});

describe('format', () => {
  it('writes signs, counts and ranges', () => {
    expect(signed(2.49)).toBe('+2.5');
    expect(signed(-0.95)).toBe('−0.9');
    expect(signed(0.01)).toBe('0.0');
    expect(count(6596098)).toBe('6.60M');
    expect(count(1538)).toBe('1,538');
    expect(count(0)).toBe('0');
    expect(range(-2.97, 1.07)).toBe('−3.0 to +1.1');
  });
});
