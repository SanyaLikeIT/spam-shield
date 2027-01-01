import { readFileSync } from "node:fs";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";
import { exceededOnTest } from "./config";
import { Plot } from "./Plot";
import { include, matrix, thresholdFor, validate, verified } from "./metrics";
import type { Experiment } from "./metrics";

const raw = readFileSync("public/development.json", "utf8");
const bytes = new TextEncoder().encode(raw).buffer;
const pin = readFileSync("src/development.sha256", "utf8");

it("verifies the checked-in bytes and rejects a substituted report", async () => {
  const results = await verified(bytes, pin);
  const sms = results[0]!;
  expect(sms.slices.filter((r) => include(r, "Distillation")).length).toBe(3);
  expect(
    sms.slices
      .filter((r) => include(r, "ONNX trade-offs"))
      .some((r) => r.research),
  ).toBe(true);
  await expect(
    verified(new TextEncoder().encode(raw + " ").buffer, pin),
  ).rejects.toThrow(/digest/);
});
it("does not label development results as final or accept inconsistent counts", () => {
  const data: Experiment[] = JSON.parse(raw);
  data[0]!.partition = "test";
  expect(() => validate(data)).toThrow();
  data[0]!.partition = "dev";
  data[0]!.slices[0]!.tp[50] = -1;
  expect(() => validate(data)).toThrow();
  expect(thresholdFor("test", 85)).toBe(50);
  expect(thresholdFor("dev", 85)).toBe(85);
});
it("maps every point to real counts and keeps undefined precision empty", () => {
  const data: Experiment[] = JSON.parse(raw);
  for (const run of data) {
    for (const s of run.slices) {
      expect(matrix(s, 0)).toMatchObject({ tn: 0, fn: 0, recall: 1 });
      const { tn, fp, tp, fn } = matrix(s, 50);
      expect(tn + fp + tp + fn).toBe(s.n);
      if (!s.tp[100] && !s.fp[100]) expect(matrix(s, 100).precision).toBeNull();
      expect(() => matrix(s, 101)).toThrow();
    }
  }
});
it("renders an explicit empty slice without invented points", () => {
  const markup = renderToStaticMarkup(
    <Plot series={[{ name: "empty", points: [] }]} xLabel="x" yLabel="y" />,
  );
  expect(markup).toContain("No observations");
  expect(markup).not.toContain("circle");
});

it("authenticates final aggregates separately and binds each model to its split", async () => {
  const test = readFileSync("public/test.json", "utf8");
  const frozen = new TextEncoder().encode(test).buffer;
  const digest = readFileSync("src/test.sha256", "utf8");
  await expect(verified(frozen, digest)).rejects.toThrow(/partition/);
  await expect(verified(bytes, digest, "test")).rejects.toThrow(/digest/);
  const runs = await verified(frozen, digest, "test");
  const dev = await verified(bytes, pin);
  for (const [i, run] of runs.entries()) {
    expect(run.split).toBe(dev[i]!.split);
    expect(run.run).not.toBe(dev[i]!.run);
    expect(run.slices.map((s) => s.version)).toEqual(
      dev[i]!.slices.map((s) => s.version),
    );
    for (const [j, s] of run.slices.entries()) {
      expect(s.policy).toBeDefined();
      expect(s.research).toBe(
        dev[i]!.slices[j]!.research || exceededOnTest(s.model, s.device),
      );
    }
  }
});
