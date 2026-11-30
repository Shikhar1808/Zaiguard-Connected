// Captures every dashboard page in light and dark mode for visual review.
// usage: node scripts/screenshots.mjs <baseUrl> <outDir> [password]
import { chromium } from "@playwright/test";
import fs from "node:fs";

const [base = "http://localhost:3100", out = "screenshots", password = "zaiguard-admin"] = process.argv.slice(2);
fs.mkdirSync(out, { recursive: true });

const browser = await chromium.launch();
for (const theme of ["light", "dark"]) {
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, colorScheme: theme });
  const page = await ctx.newPage();
  await page.goto(`${base}/login`);
  await page.screenshot({ path: `${out}/${theme}-login.png` });
  await page.fill("input[name=username]", "admin");
  await page.fill("input[name=password]", password);
  await page.click("button[type=submit]");
  await page.waitForURL(`${base}/`);
  const firstAlert = await page.evaluate(async () => (await (await fetch("/api/alerts?size=1&range=90d")).json()).items[0]?.alert_id);
  const pages = ["/", "/alerts", `/alerts/${firstAlert}`, "/cameras", "/cameras/lobby_cam", "/analytics", "/rules",
                 "/settings", "/system", "/about"];
  for (const p of pages) {
    await page.goto(base + p);
    await page.waitForLoadState("networkidle").catch(() => {});
    await page.waitForTimeout(1800);
    const name = p === "/" ? "overview" : p.slice(1).replace(/\//g, "_").slice(0, 40);
    await page.screenshot({ path: `${out}/${theme}-${name}.png`, fullPage: p === "/about" || p === "/" || p === "/analytics" });
  }
  await ctx.close();
}
await browser.close();
console.log("screenshots in", out);
