import type { Interval } from "./stats";

export interface Point {
  checked: number;
  audited: Interval;
  usual: Interval | undefined;
}

const LEFT = 40;
const GUTTER = 104; // room for the row names, so that nothing is drawn over them
/** Draw at the real width, so that the text keeps its size on a phone. */
const widthOf = (holder: HTMLElement) => Math.max(holder.clientWidth, 280);
const percent = (value: number) => `${+(100 * value).toFixed(1)}%`;
const keep = (value: number) => Math.min(Math.max(value, 0), 1);

/** Top of the axis: a round number that shows the 10% line and everything drawn. */
function top(values: number[]): number {
  const highest = Math.max(0.15, ...values.map(keep)) * 1.05;
  return [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1].find((round) => highest <= round) ?? 1;
}

/** One line from 0% up: the error range, the usual claim, the model alone and the 10% line. */
export function drawScale(
  holder: HTMLElement,
  limit: number,
  model: number,
  latest: Point | undefined,
  truth: number | undefined,
): void {
  const WIDTH = widthOf(holder);
  const end = top([model, latest?.audited.high ?? 0, truth ?? 0]);
  const x = (value: number) => GUTTER + ((WIDTH - GUTTER - 8) * Math.min(keep(value), end)) / end;
  const bar = (one: Interval) => ({ from: x(one.low), size: Math.max(x(one.high) - x(one.low), 2) });
  const parts: string[] = [];
  if (latest) {
    const mine = bar(latest.audited);
    parts.push(`<rect class="audited" x="${mine.from}" y="28" width="${mine.size}" height="14" rx="2"/>`);
    parts.push(`<text x="0" y="40">Your range</text>`);
    if (latest.usual) {
      const usual = bar(latest.usual);
      parts.push(`<rect class="usual" x="${usual.from}" y="60" width="${usual.size}" height="10"/>`);
      parts.push(`<text x="0" y="70">Usual method</text>`);
    }
  }
  const at = x(model);
  parts.push(`<path class="model" d="M${at} 104 l-6 -11 h12 z"/><text x="0" y="102">Model alone</text>`);
  parts.push(`<line class="limit" x1="${x(limit)}" x2="${x(limit)}" y1="18" y2="110"/>`);
  parts.push(`<text x="${x(limit)}" y="12" text-anchor="middle">10% line</text>`);
  if (truth !== undefined) {
    parts.push(`<line class="truth" x1="${x(truth)}" x2="${x(truth)}" y1="22" y2="110"/>`);
  }
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((share) => share * end);
  for (const [i, tick] of ticks.entries()) {
    const anchor = i === 0 ? "start" : i === ticks.length - 1 ? "end" : "middle";
    parts.push(`<text x="${x(tick)}" y="127" text-anchor="${anchor}">${percent(tick)}</text>`);
  }
  const said = latest
    ? `Your range is ${percent(keep(latest.audited.low))} to ${percent(latest.audited.high)}.`
    : "No strips checked yet.";
  holder.innerHTML =
    `<svg viewBox="0 0 ${WIDTH} 132" role="img" aria-label="${said} The model alone says ${percent(model)}.">` +
    `<line class="axis" x1="${GUTTER}" x2="${WIDTH - 8}" y1="110" y2="110"/>${parts.join("")}</svg>`;
}

/** Error range against strips checked: a filled band for M7 and an outline for the usual method. */
export function drawHistory(
  holder: HTMLElement,
  limit: number,
  points: Point[],
  truth: number | undefined,
): void {
  if (points.length < 2) {
    holder.innerHTML = "<p>Check at least two strips to see a chart.</p>";
    return;
  }
  const WIDTH = widthOf(holder);
  const height = 180;
  const bottom = height - 42;
  const last = points.at(-1)!.checked;
  const first = points[0]!.checked;
  // Early ranges can be very wide. The axis follows what was seen from the fifth point on.
  const settled = points.length > 6 ? points.slice(4) : points;
  const end = top([...settled.map((one) => one.audited.high), truth ?? 0]);
  const x = (checked: number) => LEFT + ((WIDTH - LEFT - 6) * (checked - first)) / (last - first);
  const y = (value: number) => bottom - ((bottom - 8) * Math.min(keep(value), end)) / end;
  const outline = (list: [number, Interval][]) =>
    [
      ...list.map(([checked, one]) => `${x(checked)},${y(one.high)}`),
      ...list.toReversed().map(([checked, one]) => `${x(checked)},${y(one.low)}`),
    ].join(" ");
  const usual = points.flatMap((one): [number, Interval][] => (one.usual ? [[one.checked, one.usual]] : []));
  const level = (value: number, kind: string) =>
    `<line class="${kind}" x1="${LEFT}" x2="${WIDTH - 6}" y1="${y(value)}" y2="${y(value)}"/>`;
  const labels = [0, limit, end]
    .map((value) => `<text x="${LEFT - 6}" y="${y(value) + 4}" text-anchor="end">${percent(value)}</text>`)
    .join("");
  holder.innerHTML =
    `<svg viewBox="0 0 ${WIDTH} ${height}" role="img" aria-label="Error range from strip ${first} to ${last}">` +
    level(0, "axis") +
    `<polygon class="band" points="${outline(points.map((one) => [one.checked, one.audited]))}"/>` +
    (usual.length > 1 ? `<polygon class="usual" points="${outline(usual)}"/>` : "") +
    level(limit, "limit") +
    (truth === undefined ? "" : level(truth, "truth")) +
    labels +
    `<text x="${LEFT}" y="${bottom + 17}">${first}</text>` +
    `<text x="${WIDTH - 6}" y="${bottom + 17}" text-anchor="end">${last} strips</text>` +
    `<text x="${(LEFT + WIDTH) / 2}" y="${height - 5}" text-anchor="middle">Filled: your range. Outline: usual method.</text></svg>`;
}
