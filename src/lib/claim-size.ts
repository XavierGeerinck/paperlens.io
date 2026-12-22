/** An eye chart: 1 at the top of the list, 0 by the fourteenth line, one size from there on. */
export function claimSize(index: number): string {
  const f = Math.max(0, 1 - index / 14) ** 1.25;
  return `calc(${(26 + 8 * f).toFixed(1)}px + ${(0.35 + 2.6 * f).toFixed(2)}vw)`;
}
