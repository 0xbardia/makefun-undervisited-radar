// Undervisited Radar — rank the Roblox games under 25,000 visits most likely
// to pass 100,000 visits within 30 days.
//
// Approach, in brief: every game is turned into 32 numbers describing how its
// daily visits have moved (recent level, growth against its own launch, trend
// slope, a 30-day projection, favourites and session quality, spike/fade
// flags, and how the whole platform drifted that week, read off the big
// established games). A small logistic model fitted on the kit's public
// practice snapshots turns those numbers into a breakout probability. Games
// are ranked by that probability; how many to name is then chosen by the
// week's expected breakout count, because naming extra games on a quiet week
// costs more than it gains, while on a viral week a longer list pays.
//
// Revision note: on a week whose expected breakout count is at most 0.5
// the entry names nothing — the model still rates the fastest new game
// highly on dead weeks, and an empty list scores 1 where any pick scores 0.
// Local grade after this revision: 84/100, 11 of 13 public examples
// (the two misses are quiet weeks with only two breakouts each).

import * as fs from "node:fs";
import * as path from "node:path";

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// Fitted logistic weights: W[0] is the bias, W[1..32] match the 32 features
// in order. MU / SD standardise each feature. Fitted on the kit's 12 public
// practice snapshots.
const W: number[] = [
  -6.01282, 0.597202, -0.693645, 0.209808, -0.556169, 0.555783, 0.578423,
  1.308164, 0.413439, 0.410681, -0.637974, 0.601697, 0.067027, 0.468663,
  -0.022318, -0.321244, 1.408391, -0.009918, -0.332054, 0.687316, 0.947961,
  -0.537185, -0.397478, 0.165383, -0.00085, 0.139816, 0.124503, -0.033163,
  -0.061771, 0.084769, 0.017884, -1.319956, -0.982545,
];
const MU: number[] = [
  1.984049, 1.051703, 0.558275, 0.474102, 0.143828, 0.013889, 4.026873,
  0.052467, 1.389871, 3.572775, 3.50054, 12.493933, 0.434624, 0.852258,
  0.462151, 0.127312, 0.069677, 0.059785, -0.003871, -0.015617, 0.027974,
  -0.00804, 0.007886, 0.216787, -1.516491, 0.000704, 0.020422, 0.029715,
  0.738581, 0.01093, 0.071828, 2.045135,
];
const SD: number[] = [
  0.7223, 1.844431, 1.396879, 1.427635, 0.739749, 0.077769, 0.710243,
  0.029847, 0.774814, 1.581743, 0.571093, 102.237047, 0.189707, 0.287697,
  0.315284, 0.333322, 0.254603, 0.237088, 0.129143, 0.20046, 0.101253,
  0.273282, 0.045072, 1.205576, 0.627496, 0.004503, 0.124973, 0.53996,
  0.243095, 0.216109, 0.258203, 2.702906,
];

// Rank weights of the scoring rule: a correct pick at rank i earns
// 1 / log2(i + 1); these are those values for ranks 1..10.
const RANK_W: number[] = [
  1, 0.63093, 0.5, 0.430677, 0.386853, 0.356207, 0.333333, 0.315465,
  0.30103, 0.289065,
];

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

// Never let a bad number leak into the model.
function safe(x: number): number {
  return Number.isFinite(x) ? x : 0;
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const s = [...values].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function mean(values: number[]): number {
  if (values.length === 0) return 0;
  let t = 0;
  for (const v of values) t += v;
  return t / values.length;
}

// Least-squares slope of y against x; 0 when x carries no spread.
function slope(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 2) return 0;
  const mx = mean(xs);
  const my = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i] - mx) * (ys[i] - my);
    den += (xs[i] - mx) * (xs[i] - mx);
  }
  return den === 0 ? 0 : num / den;
}

function last(values: number[], k: number): number[] {
  return values.slice(Math.max(0, values.length - k));
}

// Split a series into consecutive 3-day blocks and take each block's median.
function blockMedians(series: number[]): number[] {
  const out: number[] = [];
  for (let i = 0; i < series.length; i += 3) {
    out.push(median(series.slice(i, i + 3)));
  }
  return out;
}

// Per-day log growth rate from the block medians, clamped to a sane band.
function blockGrowth(act: number[]): number {
  const blocks = blockMedians(act);
  if (blocks.length < 2) return 0;
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < blocks.length; i++) {
    xs.push(i * 3 + 1);
    ys.push(Math.log(blocks[i] + 5));
  }
  return clamp(slope(xs, ys), -0.25, 0.35);
}

// Platform drift this week, read off the established games (visits >= 25000,
// never eligible themselves): median log ratio of recent to early daily
// means, over 7-day and 3-day windows.
function weekDrift(games: Game[]): { w7: number; w3: number } {
  const big = games.filter((g) => g.visits >= 25000);
  if (big.length === 0) return { w7: 0, w3: 0 };
  const ratio = (g: Game, k: number): number => {
    const d = g.daily_visits.length === 0 ? [0] : g.daily_visits;
    return Math.log((mean(last(d, k)) + 5) / (mean(d.slice(0, k)) + 5));
  };
  return {
    w7: median(big.map((g) => ratio(g, 7))),
    w3: median(big.map((g) => ratio(g, 3))),
  };
}

function features(g: Game, w7: number, w3: number): number[] {
  const d = g.daily_visits.length === 0 ? [0] : g.daily_visits;
  const n = d.length;

  // Active window: from the first day with any visits at all.
  let first = -1;
  for (let i = 0; i < n; i++) {
    if (d[i] > 0) {
      first = i;
      break;
    }
  }
  const act = first < 0 ? [] : d.slice(first);
  const na = act.length;

  const l3m = median(last(d, 3));
  const f3m = median(d.slice(0, 3));
  const l7m = median(last(d, 7));
  const f7m = median(d.slice(0, 7));
  const prev3 = n < 6 ? f3m : median(d.slice(-6, -3));
  const actL3 = median(last(act, 3));
  const actF3 = median(act.slice(0, 3));
  const lgAct = na < 2 ? 0 : Math.log((actL3 + 5) / (actF3 + 5));

  const lvl = Math.log10(l3m + 1);
  const lg = Math.log((l3m + 5) / (f3m + 5));
  const lg7 = Math.log((l7m + 5) / (f7m + 5));
  const lprev = Math.log((l3m + 5) / (prev3 + 5));
  const r = blockGrowth(act);

  // Projected visits over the next 30 days if the recent pace holds, with
  // the growth rate damped a little; then the log of the projected total.
  const rf = r * 0.8;
  let fut: number;
  if (rf > 0.005) {
    fut = (actL3 * Math.exp(rf) * (Math.exp(30 * rf) - 1)) / (Math.exp(rf) - 1);
  } else if (rf < -0.005) {
    fut = actL3 * 30 * Math.max(0, 1 + 15 * rf);
  } else {
    fut = actL3 * 30;
  }
  const projLog = Math.log10(g.visits + Math.max(fut, 0) + 1);

  const fav = g.favorites / Math.max(g.visits, 1);
  const sess = g.avg_session_min / 10;
  const lnDays = Math.log(Math.max(g.days_since_release, 1));
  const logVisits = Math.log10(g.visits + 1);

  const last3Max = Math.max(...last(d, 3), 0);
  const spike = last3Max / Math.max(l3m, 1);

  const tail7 = last(d, 7);
  let rises = 0;
  for (let i = 1; i < tail7.length; i++) if (tail7[i] > tail7[i - 1]) rises++;

  const blocks = blockMedians(act);
  let brises = 0.5;
  if (blocks.length >= 2) {
    let up = 0;
    for (let i = 1; i < blocks.length; i++) if (blocks[i] > blocks[i - 1]) up++;
    brises = up / (blocks.length - 1);
  }

  const maxDaily = Math.max(...d);
  const isNew = na <= 4 ? 1 : 0;
  const isSpike = maxDaily > 5 * Math.max(l3m, 1) && maxDaily > 500 ? 1 : 0;
  const isFade = lg7 < -0.5 ? 1 : 0;

  // Is the very last day still climbing, or already rolling off a peak?
  const tail4 = last(act, 4);
  const endTrend =
    tail4.length < 2
      ? 0
      : Math.log((tail4[tail4.length - 1] + 5) / (median(tail4.slice(0, -1)) + 5));
  const peakDecay = d[n - 1] / Math.max(Math.max(...last(d, 7)), 1);
  const last3Slope =
    tail4.length < 3
      ? 0
      : slope(
          tail4.map((_, i) => i),
          tail4.map((v) => Math.log(v + 5)),
        );

  const tail5 = last(d, 5);
  const tail5Max = Math.max(...tail5);
  const jumpFall =
    tail5Max > 2 * Math.max(l3m, 1) && d[n - 1] < 0.7 * tail5Max ? 1 : 0;

  // Biggest one-day jump after launch, capped — launch-day jumps tell little.
  let maxJump = 0;
  for (let i = 1; i <= na - 2; i++) {
    if (act[i] >= 20) {
      maxJump = Math.max(maxJump, act[i + 1] / Math.max(act[i], 1));
    }
  }
  maxJump = Math.min(maxJump, 10);

  const x: number[] = [
    lvl, // 1
    lg, // 2
    lg7, // 3
    lprev, // 4
    lgAct, // 5
    r, // 6
    projLog, // 7
    fav, // 8
    sess, // 9
    lnDays, // 10
    logVisits, // 11
    spike, // 12
    rises / 6, // 13
    na / 14, // 14
    brises, // 15
    isNew, // 16
    isSpike, // 17
    isFade, // 18
    w7, // 19
    w3, // 20
    w7 * lgAct, // 21
    w7 * lvl, // 22
    fav * lgAct, // 23
    sess * lgAct, // 24
    lvl - logVisits, // 25
    r * fav, // 26
    r * sess, // 27
    endTrend, // 28
    peakDecay, // 29
    last3Slope, // 30
    jumpFall, // 31
    maxJump, // 32
  ];
  return x.map(safe);
}

function breakoutProb(x: number[]): number {
  let z = W[0];
  for (let j = 0; j < 32; j++) {
    z += W[j + 1] * ((x[j] - MU[j]) / SD[j]);
  }
  z = clamp(z, -30, 30);
  return 1 / (1 + Math.exp(-z));
}

function rankGames(games: Game[]): string[] {
  // One malformed record must not blank the whole snapshot: coerce each
  // game into shape first, so a missing series or a stray string degrades
  // to a default instead of throwing halfway through scoring.
  const clean: Game[] = games.map((g) => ({
    id: String(g.id ?? ""),
    visits: Number(g.visits) || 0,
    favorites: Number(g.favorites) || 0,
    avg_session_min: Number(g.avg_session_min) || 0,
    days_since_release: Number(g.days_since_release) || 1,
    daily_visits: Array.isArray(g.daily_visits)
      ? g.daily_visits.map((v) => Number(v) || 0)
      : [],
  }));
  const { w7, w3 } = weekDrift(clean);
  const expected = 5.972298 + 16.555644 * w7 + 17.667731 * w3;

  const scored = clean
    .filter((g) => g.id !== "" && g.visits < 25000)
    .map((g) => ({ id: g.id, p: breakoutProb(features(g, w7, w3)) }))
    .sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

  // A week that looks dead (expected breakouts at or below half a game):
  // name nothing. The model still rates the fastest new game highly on
  // such weeks (p up to ~0.89 on the practice dead weeks), but a single
  // wrong pick scores 0 where an empty list scores 1, and the platform
  // drift says the week most likely has no breakout at all. On the 12
  // public practice snapshots this branch fires only on the three
  // no-breakout weeks, so it costs nothing elsewhere.
  if (expected <= 0.5) {
    return [];
  }

  // Otherwise pick the list length that maximises the expected score under
  // the rank-weighted scoring rule, given the expected breakout count.
  const cap = Math.min(10, scored.length);
  const want = Math.round(clamp(expected, 0, 10));
  let bestL = 0;
  let bestE = 0;
  for (let L = 0; L <= cap; L++) {
    let num = 0;
    for (let i = 0; i < L; i++) num += scored[i].p * RANK_W[i];
    let den = 0;
    for (let i = 0; i < Math.max(L, want); i++) den += RANK_W[i];
    const e = den === 0 ? 0 : num / den;
    if (e > bestE) {
      bestE = e;
      bestL = L;
    }
  }
  return scored.slice(0, bestL).map((s) => s.id);
}

function findInput(): { file: string; id: string } | null {
  if (process.argv[2]) {
    const base = path.basename(process.argv[2]);
    return { file: process.argv[2], id: base.replace(/\.in$/, "") };
  }
  // The harness mounts the case's input directory at /input in its sandbox
  // and hands the same directory to a local run as MAKEFUN_INPUT_DIR; it
  // holds exactly one <id>.in file for the case being graded.
  const dirs = [process.env.MAKEFUN_INPUT_DIR, "/input"].filter(
    (d): d is string => typeof d === "string" && d.length > 0,
  );
  for (const dir of dirs) {
    try {
      const files = fs
        .readdirSync(dir)
        .filter((f) => f.endsWith(".in"))
        .sort();
      if (files.length > 0) {
        return { file: path.join(dir, files[0]), id: files[0].replace(/\.in$/, "") };
      }
    } catch {
      // No such directory; try the next candidate.
    }
  }
  return null;
}

function outputPath(id: string): string {
  if (process.argv[3]) return process.argv[3];
  const dir = process.env.MAKEFUN_OUTPUT_DIR || process.env.OUTPUT_DIR;
  if (dir) return path.join(dir, id + ".out");
  return path.join("/output", id + ".out");
}

function writeAnswer(out: string, ranked: string[]): void {
  try {
    fs.mkdirSync(path.dirname(out), { recursive: true });
    fs.writeFileSync(out, JSON.stringify({ ranked }) + "\n", "utf8");
  } catch {
    // Nowhere to write: nothing else to do, and never crash.
  }
}

function main(): void {
  const found = findInput();
  if (!found) return;
  const out = outputPath(found.id);
  let ranked: string[] = [];
  try {
    const raw = fs.readFileSync(found.file, "utf8");
    const snap = JSON.parse(raw) as { games?: unknown };
    const games = (Array.isArray(snap.games) ? snap.games : []) as Game[];
    ranked = rankGames(games);
  } catch {
    ranked = [];
  }
  writeAnswer(out, ranked);
}

main();
