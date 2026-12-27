import { expect, test } from "vitest";
import { combinedInterval, spreadRates, trustInModel, usualInterval, type Evidence } from "../src/stats";
import cases from "./cases.json";

interface Case extends Evidence {
  m7: [number, number];
  usual: [number, number];
}

const saved = cases as unknown as Case[];

test("there are saved cases", () => expect(saved.length).toBe(24));

test.each(saved.map((one, i) => [i, one] as const))("case %i matches Python to 0.1 points", (_, one) => {
  const mine = combinedInterval(one);
  expect(Math.abs(mine.low - one.m7[0])).toBeLessThan(0.001);
  expect(Math.abs(mine.high - one.m7[1])).toBeLessThan(0.001);
  const usual = usualInterval(one);
  expect(usual.low).toBeCloseTo(one.usual[0], 9);
  expect(usual.high).toBeCloseTo(one.usual[1], 9);
});

test("the usual interval collapses when nothing is found, and M7 does not", () => {
  const nothing: Evidence = { ...saved[0]!, yUnflagged: Array(50).fill(0), yFlagged: [], fFlagged: [], sizes: [9000, 0], modelBurden: 0 };
  const usual = usualInterval(nothing);
  expect(usual.high - usual.low).toBe(0);
  expect(combinedInterval(nothing).high).toBeGreaterThan(0.001);
});

test("false alarms are not trusted", () => {
  expect(trustInModel([0, 0, 0], [0.1, 0.2, 0.5])).toBe(0);
  expect(trustInModel([0.1, 0.2, 0.5], [0.1, 0.2, 0.5])).toBeCloseTo(1, 6);
});

test("spread quantiles match known Beta values", () => {
  // From scipy.stats.beta.ppf([0.5, 0.975], 0.5, 5).
  const vague = spreadRates([[1, { a: 0.5, b: 5 }]], 20_001);
  expect(vague[10_000]).toBeCloseTo(0.046687, 4);
  expect(vague[Math.round(0.975 * 20_000)]).toBeCloseTo(0.409567, 3);
});
