import { byId } from './data';

export type Route = { view: 'board' } | { view: 'model'; id: string; focus: 'trace' | null };

/**
 * #/ is the leaderboard, #/model/<id> a model's dashboard. The two older deep links to the
 * per-token view (#/model/C/traces and #/model/C?at=traces) still open it and scroll to it.
 * Anything else falls back to the leaderboard.
 */
export function parse(hash: string): Route {
  const m = /^#?\/?model\/([^/?]+)(?:\/([^?]*))?(?:\?(.*))?$/.exec(hash);
  if (!m) return { view: 'board' };
  const id = decodeURIComponent(m[1] ?? '');
  if (!byId(id)) return { view: 'board' };
  const at = new URLSearchParams(m[3] ?? '').get('at');
  const focus = m[2] === 'traces' || m[2] === 'trace' || at === 'traces' || at === 'trace' ? 'trace' : null;
  return { view: 'model', id, focus };
}

export const href = (id?: string) => (id ? `#/model/${encodeURIComponent(id)}` : '#/');
