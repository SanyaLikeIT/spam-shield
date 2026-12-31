import { defineConfig } from "@playwright/test";

const gpu = process.env.SPAMSHIELD_TEST_CUDA === "1";
export default defineConfig({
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
  webServer: [
    {
      command:
        "./" + (gpu ? ".venv-cuda" : ".venv") + "/bin/python -m spamshield api",
      cwd: "..",
      url: "http://127.0.0.1:8000/health",
      timeout: 60000,
    },
    {
      command: "npm run preview",
      url: "http://127.0.0.1:5173",
      timeout: 30000,
    },
  ],
});
