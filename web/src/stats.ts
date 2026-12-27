// The combined method (M7) and the usual interval, written to match beataudit/audit in Python.

export interface Prior {
  a: number;
  b: number;
  error_variance: number;
}

/** What has been checked so far, and what the model said about the whole recording. */
export interface Evidence {
  prior: Prior;
  sizes: [unflagged: number, flagged: number];
  modelBurden: number;
  yUnflagged: number[];
  yFlagged: number[];
  fFlagged: number[];
}

export interface Interval {
  low: number;
  middle: number;
  high: number;
}

const STRIP_BEATS = 10;
const PSEUDO_COUNT = 5;
const DOUBT = 0.1;
const VAGUE = { a: 0.5, b: 5 };
const DRAWS = 20_000;

/** Small seeded generator (mulberry32), so that the same checks always give the same interval. */
function makeRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class Sampler {
  constructor(private readonly random: () => number) {}

  normal(): number {
    const radius = Math.sqrt(-2 * Math.log(1 - this.random()));
    return radius * Math.cos(2 * Math.PI * this.random());
  }

  /** Marsaglia and Tsang 2000. Shapes under 1 are lifted by one and scaled back. */
  gamma(shape: number): number {
    if (shape < 1) return this.gamma(shape + 1) * Math.pow(1 - this.random(), 1 / shape);
    const d = shape - 1 / 3;
    const c = 1 / Math.sqrt(9 * d);
    for (;;) {
      const x = this.normal();
      const v = Math.pow(1 + c * x, 3);
      if (v > 0 && Math.log(1 - this.random()) < 0.5 * x * x + d - d * v + d * Math.log(v)) return d * v;
    }
  }

  studentT(freedom: number): number {
    return this.normal() / Math.sqrt((2 * this.gamma(freedom / 2)) / freedom);
  }

  /** Number of hits in many tries: a Poisson count when hits are rare, otherwise a rounded normal. */
  binomial(tries: number, chance: number): number {
    const mean = tries * chance;
    if (mean < 30) {
      let count = 0;
      for (let left = mean; ; count++) {
        left += Math.log(1 - this.random());
        if (left < 0) return Math.min(count, tries);
      }
    }
    const drawn = Math.round(mean + Math.sqrt(mean * (1 - chance)) * this.normal());
    return Math.min(Math.max(drawn, 0), tries);
  }
}

function logGamma(x: number): number {
  const parts = [
    76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2,
    -0.5395239384953e-5,
  ];
  let sum = 1.000000000190015;
  parts.forEach((part, i) => (sum += part / (x + 1 + i)));
  return -(x + 5.5) + (x + 0.5) * Math.log(x + 5.5) + Math.log((2.5066282746310005 * sum) / x);
}

const logBeta = (a: number, b: number) => logGamma(a) + logGamma(b) - logGamma(a + b);
const sum = (values: number[]) => values.reduce((total, value) => total + value, 0);
const mean = (values: number[]) => (values.length ? sum(values) / values.length : 0);
const squares = (values: number[]) => {
  const middle = mean(values);
  return sum(values.map((value) => (value - middle) ** 2));
};
const limit = (value: number) => Math.min(Math.max(value, 0), 1);

interface Shape {
  a: number;
  b: number;
}

/**
 * Evenly spread quantiles of a mixture of two Beta distributions, in rising order.
 *
 * Random draws would do the same job, but their upper end jumps around when few strips are
 * checked. The chance is added up over a grid that is finer near zero, where most of it lies.
 */
export function spreadRates(parts: [weight: number, shape: Shape][], count: number): Float64Array {
  const steps = 4000;
  const power = Math.max(2, 2 / Math.min(...parts.map(([, shape]) => shape.a)));
  const density = (t: number) => {
    const x = t ** power;
    return sum(
      parts.map(([weight, { a, b }]) =>
        weight === 0
          ? 0
          : weight *
            Math.exp((a * power - 1) * Math.log(t) + (b - 1) * Math.log1p(-x) - logBeta(a, b)) *
            power,
      ),
    );
  };
  const reached = new Float64Array(steps + 1);
  for (let i = 1; i <= steps; i++) reached[i] = reached[i - 1]! + density((i - 0.5) / steps) / steps;
  const total = reached[steps]!;
  const rates = new Float64Array(count);
  let cell = 1;
  for (let i = 0; i < count; i++) {
    const wanted = ((i + 0.5) / count) * total;
    while (cell < steps && reached[cell]! < wanted) cell++;
    const inside = (wanted - reached[cell - 1]!) / (reached[cell]! - reached[cell - 1]! || 1);
    rates[i] = ((cell - 1 + inside) / steps) ** power;
  }
  return rates;
}

/** Slope of y against f in the checked flagged strips, kept between 0 and 1. */
export function trustInModel(y: number[], f: number[]): number {
  if (f.length < 2) return 0;
  const [yMean, fMean] = [mean(y), mean(f)];
  const together = sum(y.map((value, i) => (value - yMean) * (f[i]! - fMean)));
  return limit(together / (squares(f) + 1e-9));
}

/** M7: model predictions, checked strips and a prior from other patients, combined. */
export function combinedInterval(evidence: Evidence, seed = 1): Interval {
  const { prior, sizes, modelBurden, yUnflagged, yFlagged, fFlagged } = evidence;
  const sampler = new Sampler(makeRandom(seed));
  const total = sizes[0] + sizes[1];

  const checked = yUnflagged.length;
  const seen = sum(yUnflagged);
  const left = (sizes[0] - checked) * STRIP_BEATS;
  const logChance = (p: { a: number; b: number }) =>
    logBeta(p.a + seen, p.b + checked - seen) - logBeta(p.a, p.b);
  const odds = Math.log(DOUBT / (1 - DOUBT)) + logChance(VAGUE) - logChance(prior);
  const vagueChance = 1 / (1 + Math.exp(-odds));

  const trust = trustInModel(yFlagged, fFlagged);
  const errors = yFlagged.map((value, i) => value - trust * fFlagged[i]!);
  const count = errors.length;
  const freedom = Math.max(count - 1, 0) + PSEUDO_COUNT;
  const variance = (squares(errors) + PSEUDO_COUNT * prior.error_variance) / freedom;
  const spread = sizes[1] ? Math.sqrt((variance / Math.max(count, 1)) * (1 - count / sizes[1])) : 0;
  const known = seen / total + trust * modelBurden + (sizes[1] / total) * mean(errors);

  const updated = (p: Shape): Shape => ({ a: p.a + seen, b: p.b + checked - seen });
  const rates = spreadRates(
    [
      [vagueChance, updated(VAGUE)],
      [1 - vagueChance, updated(prior)],
    ],
    DRAWS,
  );
  const draws = new Float64Array(DRAWS);
  for (let i = 0; i < DRAWS; i++) {
    const missed = sampler.binomial(left, rates[i]!) / STRIP_BEATS;
    draws[i] = limit(known + missed / total + (sizes[1] / total) * spread * sampler.studentT(freedom));
  }
  draws.sort();
  const at = (share: number) => draws[Math.round(share * (DRAWS - 1))]!;
  return { low: at(0.025), middle: at(0.5), high: at(0.975) };
}

/** M3, the usual large-sample interval. It shrinks to a point when every checked strip agrees. */
export function usualInterval(evidence: Evidence): Interval {
  const { sizes, modelBurden, yUnflagged, yFlagged, fFlagged } = evidence;
  const total = sizes[0] + sizes[1];
  const groups = [yUnflagged, yFlagged.map((value, i) => value - fFlagged[i]!)];
  let middle = modelBurden;
  let variance = 0;
  groups.forEach((errors, i) => {
    const size = sizes[i]!;
    const count = errors.length;
    middle += (size / total) * mean(errors);
    if (count > 1 && count < size) {
      variance += (size / total) ** 2 * (squares(errors) / (count - 1) / count) * (1 - count / size);
    }
  });
  const half = 1.959963984540054 * Math.sqrt(variance);
  return { low: middle - half, middle, high: middle + half };
}
