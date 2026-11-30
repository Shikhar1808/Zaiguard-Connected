import { defineConfig, devices } from "@playwright/test";

/**
 * End-to-end tests against a RUNNING stack (run_all_tests.py starts it):
 *   DASHBOARD_URL  production frontend   (default http://localhost:3100)
 *   ENGINE_URL     alert engine          (default http://127.0.0.1:18000)
 *   ADMIN_PASSWORD dashboard admin pw    (default zaiguard-admin)
 */
export default defineConfig({
  testDir: "./e2e",
  timeout: 60_000,
  expect: { timeout: 15_000 },
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [["list"], ["junit", { outputFile: process.env.PW_JUNIT || "test-results/junit.xml" }],
             ["html", { open: "never", outputFolder: "playwright-report" }]],
  use: {
    baseURL: process.env.DASHBOARD_URL || "http://localhost:3100",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
    viewport: { width: 1440, height: 900 },
  },
  projects: [
    { name: "setup", testMatch: /auth\.setup\.ts/ },
    { name: "chromium", use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 },
      storageState: "e2e/.auth/admin.json" }, dependencies: ["setup"] },
  ],
});
