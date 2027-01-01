import { test, expect } from "@playwright/test";
import { readFileSync } from "node:fs";
import type { Experiment } from "../src/metrics";

test("published results are independent of inference and keep test locked", async ({
  page,
}) => {
  const calls: string[] = [];
  page.on("request", (r) => {
    if (new URL(r.url()).port === "8000") calls.push(r.method());
  });
  const data: Experiment[] = JSON.parse(
    readFileSync("public/development.json", "utf8"),
  );
  const sms = data[0]!.slices.find((s) => s.model === "selected")!;
  await page.setViewportSize({ width: 1440, height: 1040 });
  await page.goto("/#analytics");
  await expect(page.getByTestId("ap")).toHaveText(sms.ap.toFixed(4));
  await expect(page.locator("svg.plot")).toHaveCount(3);
  await page.evaluate(() => document.fonts.ready);
  await page.screenshot({ path: "test-results/analytics.png", fullPage: true });
  const slider = page.getByRole("slider");
  await slider.press("Home");
  await expect(page.locator(".matrix td").first()).toHaveText("0TN");
  await expect(page.locator(".matrix td").last()).toHaveText(
    sms.positive.toLocaleString("en-US") + "TP",
  );
  await slider.press("End");
  await expect(page.locator(".matrix td").last()).toHaveText(
    sms.tp[100]!.toLocaleString("en-US") + "TP",
  );
  await page.getByRole("button", { name: "Distillation" }).click();
  await expect(page.locator(".scroll tbody tr")).toHaveCount(3);
  await page.getByRole("button", { name: "ONNX trade-offs" }).click();
  await expect(
    page.getByText("Research only", { exact: false }).first(),
  ).toBeVisible();
  await page
    .getByRole("combobox", { name: "Dataset" })
    .selectOption("toxicity");
  await page.getByRole("combobox", { name: "Language" }).selectOption("de");
  await page
    .getByRole("combobox", { name: "Model and device" })
    .selectOption("xlm_pooled.cuda");
  const de = data[2]!.slices.find(
    (s) => s.model === "xlm_pooled" && s.language === "de",
  )!;
  await expect(page.getByTestId("ap")).toHaveText(de.ap.toFixed(4));
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("button", { name: "Language transfer" }).click();
  await page.screenshot({
    path: "test-results/analytics-mobile.png",
    fullPage: true,
  });
  expect(
    await page.evaluate(() => document.body.scrollWidth <= innerWidth),
  ).toBe(true);
  await page.getByRole("combobox", { name: "Partition" }).selectOption("test");
  await expect(slider).toHaveCount(0);
  const final: Experiment[] = JSON.parse(
    readFileSync("public/test.json", "utf8"),
  );
  const frozen = final[2]!.slices.find(
    (s) => s.model === "xlm_pooled" && s.language === "de",
  )!;
  await expect(page.getByTestId("ap")).toHaveText(frozen.ap.toFixed(4));
  await expect(page.locator("svg.plot")).toHaveCount(3);
  await expect(page.getByText("Read-only · 50% label threshold")).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Frozen policy" }),
  ).toBeVisible();
  await expect(page.locator(".matrix td").last()).toHaveText(
    frozen.tp[50]!.toLocaleString("en-US") + "TP",
  );
  await page.getByRole("combobox", { name: "Dataset" }).selectOption("sms");
  await expect(slider).toHaveCount(0);
  await expect(page.getByTestId("ap")).toHaveText(
    final[0]!.slices.find((s) => s.model === "selected")!.ap.toFixed(4),
  );
  expect(
    await page.evaluate(() => document.body.scrollWidth <= innerWidth),
  ).toBe(true);
  expect(calls).toEqual([]);
});
