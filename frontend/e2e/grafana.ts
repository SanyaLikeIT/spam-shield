import { chromium, expect } from "@playwright/test";

const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM,
  chromiumSandbox: true,
});
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 960 },
  });
  const queries: number[] = [];
  await page.route("**/*", (route) => {
    if (new URL(route.request().url()).hostname === "127.0.0.1")
      return route.continue();
    return route.abort();
  });
  page.on("response", (response) => {
    if (response.url().includes("/api/ds/query"))
      queries.push(response.status());
  });
  await page.goto(
    "http://127.0.0.1:3000/d/spamshield/spamshield-operations?kiosk&from=now-2m&to=now",
  );
  await expect(page.getByText("Scored messages", { exact: true })).toBeVisible({
    timeout: 30000,
  });
  await expect(page.getByText("768", { exact: true }).first()).toBeVisible({
    timeout: 30000,
  });
  await expect(
    page.getByText("Request latency p95", { exact: true }),
  ).toBeVisible();
  await expect
    .poll(() => queries.filter((x) => x === 200).length)
    .toBeGreaterThan(0);
  expect(queries.every((x) => x === 200)).toBe(true);
  await page.screenshot({ path: "test-results/grafana.png" });
  console.log(
    "Grafana rendered the live 768-message counter and latency panel",
  );
} finally {
  await browser.close();
}
