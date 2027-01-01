import { test, expect } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { readFile } from "node:fs/promises";
import Papa from "papaparse";
import { pct, sample } from "../src/config";

const noModels = process.env.SPAMSHIELD_EMPTY_TEST === "1";
const gpu = process.env.SPAMSHIELD_TEST_CUDA === "1";
if (noModels) {
  test("no model artifacts", async ({ page }) => {
    await page.goto("/");
    await expect(
      page.getByText("No local model", { exact: false }).first(),
    ).toBeVisible();
    await expect(
      page.getByRole("button", { name: "Analyze message" }),
    ).toBeDisabled();
  });
} else {
  test("local prediction, comparison, explanations and languages", async ({
    page,
    request,
  }) => {
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.name));
    await page.setViewportSize({ width: 1440, height: 940 });
    await page.goto("/");
    const score = page.getByTestId("score");
    const input = page.getByRole("textbox", { name: "Message" });
    await expect(score).toBeVisible();
    await page.evaluate(() => document.fonts.ready);
    await page.screenshot({ path: "test-results/message.png", fullPage: true });
    const payload = {
      task: "sms",
      model: "selected",
      device: "cpu",
      message: { text: sample("sms", "en"), language: "en" },
    };
    const response = await request.post("http://127.0.0.1:8000/predict", {
      data: payload,
    });
    expect(response.ok()).toBeTruthy();
    const prediction = (await response.json()).prediction;
    const cli = JSON.parse(
      execFileSync(".venv/bin/python", ["-m", "spamshield", "predict"], {
        cwd: "..",
        input: JSON.stringify(payload),
        encoding: "utf8",
        timeout: 60000,
      }),
    );
    expect(cli.prediction).toEqual(prediction);
    await expect(score).toHaveText(pct(prediction.score));
    await expect(page.getByTitle(prediction.version)).toBeVisible();
    const metrics = await request.get("http://127.0.0.1:8000/metrics");
    expect(metrics.ok()).toBeTruthy();
    expect(await metrics.text()).not.toContain(payload.message.text);
    for (const method of ["Linear", "SHAP", "LIME"]) {
      await page.getByRole("button", { name: method, exact: true }).click();
      await expect(page.locator(".effect").first()).toBeVisible();
    }
    await input.focus();
    await page.keyboard.press("Tab");
    await expect(
      page.getByRole("button", { name: "Clear", exact: true }),
    ).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(input).toHaveValue("");
    await input.fill("a".repeat(16385));
    await expect(
      page.getByRole("button", { name: "Analyze message" }),
    ).toBeDisabled();
    await input.fill("The library opens at nine.");
    await page.getByRole("button", { name: "Compare models" }).click();
    await page
      .getByRole("combobox", { name: "Add comparison model" })
      .selectOption({ label: "CHAR SVC · CPU" });
    await page.getByRole("button", { name: "Run comparison" }).click();
    await expect(page.locator(".ranking button")).toHaveCount(2);
    await page.locator(".ranking button").last().click();
    await expect(page.locator(".ranking button").last()).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    await page.getByRole("combobox", { name: "Task" }).selectOption("toxicity");
    await page.getByRole("combobox", { name: "Language" }).selectOption("es");
    if (gpu) {
      await page
        .getByRole("combobox", { name: "Model", exact: true })
        .selectOption("xlm_pooled");
      await page.getByRole("combobox", { name: "Device" }).selectOption("cuda");
    }
    await page.getByRole("button", { name: "Synthetic example" }).click();
    await expect(input).toHaveValue(sample("toxicity", "es"));
    await page.getByRole("button", { name: "Analyze message" }).click();
    await expect(score).toBeVisible();
    if (gpu) {
      await page.getByRole("button", { name: "Masking" }).click();
      await expect(page.locator(".effect").first()).toBeVisible();
    }
    await page.setViewportSize({ width: 390, height: 844 });
    await page.screenshot({ path: "test-results/narrow.png", fullPage: true });
    expect(
      await page.evaluate(() => document.body.scrollWidth <= innerWidth),
    ).toBe(true);
    expect(errors).toEqual([]);
  });

  test("CSV isolation, correction, undo, export join and cleanup", async ({
    page,
  }) => {
    await page.goto("/");
    await expect(page.getByTestId("score")).toBeVisible();
    await page.getByRole("button", { name: "Batch review" }).click();
    const file = page.getByLabel("Choose CSV");
    const upload = (s: string) =>
      file.setInputFiles({
        name: "synthetic.csv",
        mimeType: "text/csv",
        buffer: Buffer.from(s),
      });
    await upload("id\n0");
    await expect(page.getByRole("alert")).toBeVisible();
    await upload(
      'id,text\n=1+1,"<a href=foo>synthetic</a>"\n=1+1,"<a href=foo>synthetic</a>"\n',
    );
    await expect(page.getByText("0 of 2 reviewed")).toBeVisible();
    await expect(page.locator("blockquote a")).toHaveCount(0);
    await page.getByRole("button", { name: /Correct to/ }).click();
    await page.getByRole("button", { name: "Skip" }).click();
    await page.getByRole("button", { name: "Undo" }).click();
    await expect(page.getByText("1 of 2 reviewed")).toBeVisible();
    await page.getByRole("button", { name: /Accept/ }).click();
    async function download(name: string) {
      const event = page.waitForEvent("download");
      await page.getByRole("button", { name }).click();
      const artifact = await event;
      expect(artifact.suggestedFilename()).toBe(name);
      const data = await readFile(await artifact.path(), "utf8");
      expect(data).not.toMatch(/synthetic|=1\+1|<a/);
      return Papa.parse<{ row_id: string; row_number: string; action: string }>(
        data,
        { header: true, skipEmptyLines: true },
      ).data;
    }
    const scores = await download("scores.csv");
    const decisions = await download("decisions.csv");
    expect(new Set(scores.map((row) => row.row_id)).size).toBe(2);
    expect(decisions.map((row) => row.action)).toEqual(["correct", "accept"]);
    for (const row of decisions.reverse())
      expect(scores.find((s) => s.row_id === row.row_id)).toMatchObject({
        row_number: row.row_number,
        action: row.action,
      });
    await page.getByRole("button", { name: "Reset" }).click();
    await expect(page.getByText("0 of 2 reviewed")).toBeVisible();
    await page.getByRole("button", { name: "Clear session" }).click();
    await expect(file).toBeAttached();
    expect(
      await page.evaluate(() => [localStorage.length, sessionStorage.length]),
    ).toEqual([0, 0]);
  });
}
