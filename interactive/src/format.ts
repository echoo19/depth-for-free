/** U+2212, the real minus sign. No en or em dashes anywhere in visible text. */
const MINUS = '−';

export const fix = (x: number, d = 1) => x.toFixed(d).replace('-', MINUS);

/** +2.5 / −1.0 / 0.0 */
export function signed(x: number, d = 1): string {
  const s = Math.abs(x).toFixed(d);
  if (Number(s) === 0) return s;
  return (x > 0 ? '+' : MINUS) + s;
}

/** 6596098 -> "6.60M", 1538 -> "1,538", 0 -> "0" */
export function count(n: number): string {
  if (n >= 1e6) return (n / 1e6).toFixed(2) + 'M';
  return n.toLocaleString('en-US');
}

export const range = (lo: number, hi: number, d = 1) => `${signed(lo, d)} to ${signed(hi, d)}`;
