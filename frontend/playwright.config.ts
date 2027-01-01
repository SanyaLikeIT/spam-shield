import { defineConfig } from "@playwright/test";

const reportOnly = process.env.SPAMSHIELD_REPORT_ONLY === "1";
const gpu = process.env.SPAMSHIELD_TEST_CUDA === "1";
const compose = process.env.SPAMSHIELD_TEST_COMPOSE === "1";
export default defineConfig({
  testMatch: reportOnly ? "analytics.spec.ts" : "*.spec.ts",
  testDir: "./e2e",
  workers: 1,
  timeout: 180000,
  expect: { timeout: 120000 },
  use: {
    baseURL: "http://127.0.0.1:5173",
    browserName: "chromium",
    launchOptions: {
      executablePath: process.env.CHROMIUM,
      chromiumSandbox: true,
    },
  },
  webServer: compose
    ? []
    : [
        ...(reportOnly
          ? []
          : [
              {
                command:
                  "./" +
                  (gpu ? ".venv-cuda" : ".venv") +
                  "/bin/python -m spamshield api",
                cwd: "..",
                url: "http://127.0.0.1:8000/health",
                timeout: 60000,
              },
            ]),
        {
          command: "npm run preview",
          url: "http://127.0.0.1:5173",
          timeout: 30000,
        },
      ],
});
