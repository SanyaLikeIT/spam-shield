import type { Device, Language, Task } from "./api";

export interface Band {
  ci95: [number, number] | null;
  undefined: number;
}
interface Bin {
  n: number;
  lo: number;
  hi: number;
  predicted: number | null;
  observed: number | null;
}
export interface Slice {
  model: string;
  family: string;
  device: Device;
  language: Language;
  version: string;
  model_run: string;
  research: boolean;
  calibration: string;
  n: number;
  positive: number;
  groups: number;
  ap: number;
  ap_interval: Band;
  brier: number;
  brier_interval: Band;
  ece: number;
  bins: Bin[];
  low: number | null;
  high: number | null;
  tp: number[];
  fp: number[];
  errors: { n: number; fp: number; fn: number }[];
  policy?: {
    flags: number | null;
    flag_precision: number | null;
    combined_recall: number | null;
    review: number;
    combined_fn: number;
  };
  p50: number;
  p95: number;
  rss: number;
  vram: number | null;
  bytes: number;
}
interface Stats {
  mean: number;
  sd: number;
}
export interface Experiment {
  partition: "dev" | "test";
  task: Task;
  run: string;
  split: string;
  registry: string;
  source: { name: string; revision: string; sha256: string };
  cpu: string;
  gpu: string;
  benchmark: string;
  repeats: { "1": number };
  bootstrap: number;
  seed: number;
  slices: Slice[];
  active: {
    run: string;
    n: number;
    groups: number;
    seeds: number[];
    points: {
      strategy: "entropy" | "random";
      budget: number;
      metrics: Record<string, { ap: Stats; recall: Stats }>;
    }[];
  };
}
export const variant = (r: Slice) => r.model + "." + r.device;
export function matrix(s: Slice, threshold: number) {
  const tp = s.tp[threshold],
    fp = s.fp[threshold];
  if (tp === undefined || fp === undefined || !Number.isInteger(threshold))
    throw new Error("Missing threshold");
  const fn = s.positive - tp,
    tn = s.n - s.positive - fp;
  return {
    tp,
    fp,
    fn,
    tn,
    precision: tp + fp ? tp / (tp + fp) : null,
    recall: s.positive ? tp / s.positive : null,
  };
}
export function macroF1(s: Slice) {
  const { tp, tn, fp, fn } = matrix(s, 50);
  return tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn);
}
export function thresholdFor(
  partition: Experiment["partition"],
  selected: number,
) {
  return partition === "dev" ? selected : 50;
}
export function validate(
  data: Experiment[],
  partition: Experiment["partition"] = "dev",
) {
  if (
    !Array.isArray(data) ||
    data.map((r) => r.task).join(",") !== "sms,email,toxicity"
  )
    throw new Error("Missing datasets");
  for (const entry of data) {
    if (
      entry.partition !== partition ||
      entry.bootstrap < 1000 ||
      new Set(entry.slices.map((s) => s.language + variant(s))).size !==
        entry.slices.length
    )
      throw new Error("Invalid experiment partition");
    for (const s of entry.slices) {
      if (
        (partition === "test" &&
          (!s.policy ||
            s.policy.review > s.n ||
            s.policy.combined_fn > s.positive)) ||
        s.positive <= 0 ||
        s.positive >= s.n ||
        s.n !== s.bins.reduce((n, b) => n + b.n, 0) ||
        s.tp.length !== 101 ||
        s.fp.length !== 101 ||
        s.tp[0] !== s.positive ||
        s.fp[0] !== s.n - s.positive ||
        [s.tp, s.fp].some((counts) =>
          counts.some(
            (v, i) =>
              !Number.isInteger(v) || v < 0 || (i > 0 && v > counts[i - 1]!),
          ),
        ) ||
        [s.ap, s.ece, s.brier].some(
          (v) => !Number.isFinite(v) || v < 0 || v > 1,
        ) ||
        s.errors.reduce((a, b) => a + b.fp, 0) !== matrix(s, 50).fp ||
        s.errors.reduce((a, b) => a + b.fn, 0) !== matrix(s, 50).fn
      )
        throw new Error("Inconsistent aggregate counts");
    }
  }
  return data;
}
export async function verified(
  bytes: ArrayBuffer,
  expected: string,
  partition: Experiment["partition"] = "dev",
) {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  if (
    Array.from(digest, (n) => n.toString(16).padStart(2, "0")).join("") !==
    expected.trim()
  )
    throw new Error("Invalid aggregate digest");
  return validate(JSON.parse(new TextDecoder().decode(bytes)), partition);
}

export const comparisons = [
  "All models",
  "Feature ablations",
  "Distillation",
  "ONNX trade-offs",
  "Language transfer",
] as const;
export type Comparison = (typeof comparisons)[number];
export function include(r: Slice, comparison: Comparison) {
  switch (comparison) {
    case "Feature ablations":
      return r.family === "linear";
    case "Distillation":
      return ["teacher", "student", "distilled"].includes(r.model);
    case "ONNX trade-offs":
      return (
        r.family === "onnx" ||
        ["student", "distilled", "selected"].includes(r.model)
      );
    case "Language transfer":
      return /_(english|pooled)$/.test(r.model);
    default:
      return true;
  }
}
