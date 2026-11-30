import AxeBuilder from "@axe-core/playwright";
import { expect, test } from "@playwright/test";

import { ADMIN_PASSWORD, ENGINE, login, postEvent, QDRANT, RUN } from "./helpers";

test.describe("authentication & roles", () => {
  test.use({ storageState: { cookies: [], origins: [] } });

  test("pages redirect to sign-in, wrong password is rejected", async ({ page }) => {
    await page.goto("/analytics");
    await expect(page).toHaveURL(/\/login\?next=%2Fanalytics/);
    await login(page, "admin", "wrong-password");
    await expect(page.getByText("Incorrect username or password")).toBeVisible();
  });

  test("sign in returns to the requested page; sign out ends the session", async ({ page }) => {
    await page.goto("/cameras");
    await page.getByLabel("Username", { exact: true }).fill("admin");
    await page.getByLabel("Password", { exact: true }).fill(ADMIN_PASSWORD);
    await page.getByRole("button", { name: /sign in/i }).click();
    await expect(page).toHaveURL(/\/cameras$/);
    await page.getByRole("button", { name: /^Account/ }).click();
    await page.getByRole("button", { name: "Sign out" }).click();
    await expect(page).toHaveURL(/\/login/);
    await page.goto("/");
    await expect(page).toHaveURL(/\/login/);
  });

  test("operators can review alerts but not change engine settings", async ({ page, request, browser }) => {
    const admin = await browser.newContext({ storageState: "e2e/.auth/admin.json" });
    const name = `op_${RUN.toLowerCase()}`;
    const created = await admin.request.post("/api/users", { data: { username: name, password: "operator-pass", role: "operator" } });
    expect(created.status()).toBe(201);
    try {
      await login(page, name, "operator-pass");
      await expect(page).toHaveURL(/\/$/);
      await page.goto("/settings");
      await expect(page.getByText("Administrator access required")).toBeVisible();
      await expect(page.getByRole("button", { name: "Save & apply" })).toHaveCount(0);
      await expect(page.getByRole("button", { name: "New rule" })).toHaveCount(0);
      const a = await postEvent(request, "violence", 0.96, `E2E_${RUN}_OPERATOR`);
      await page.goto(`/alerts/${a.alert_id}`);
      await page.getByRole("button", { name: "Confirm alert" }).click();
      await expect(page.locator("[data-status=confirmed]").first()).toBeVisible();
    } finally {
      await admin.request.delete(`/api/users/${(await created.json()).id}`);
      await admin.close();
    }
  });
});

test.describe("live operation", () => {
  test("a new CRITICAL alert appears instantly with banner, bell and feed", async ({ page, request }) => {
    await page.goto("/");
    await expect(page.getByText("Live", { exact: true })).toBeVisible();
    const cam = `E2E_${RUN}_LIVE`;
    const a = await postEvent(request, "violence", 0.97, cam);
    expect(a.tier).toBe("CRITICAL");
    const banner = page.getByTestId("critical-banner");
    await expect(banner).toContainText(cam);
    await expect(page.getByTestId("unseen-count")).toBeVisible();
    await expect(page.locator(`[data-alert-id="${a.alert_id}"]`)).toBeVisible();
    await banner.getByRole("link", { name: /review/i }).click();
    await expect(page).toHaveURL(new RegExp(`/alerts/${a.alert_id}$`));
    await expect(page.getByRole("heading", { level: 1 })).toHaveText("Violence");
  });

  test("dismissing permanently records the decision and creates a rule", async ({ page, request }) => {
    const cam = `E2E_${RUN}_DISMISS`;
    const a = await postEvent(request, "accident", 0.95, cam, "e2e_dismiss_zone");
    await page.goto(`/alerts/${a.alert_id}`);
    await page.getByRole("button", { name: "Dismiss alert" }).click();
    await expect(page.getByRole("dialog")).toContainText(cam);
    await page.getByRole("button", { name: "Dismiss permanently" }).click();
    await expect(page.locator("[data-status=dismissed]").first()).toBeVisible();
    await expect(page.getByText(/dismissed by admin/i)).toBeVisible();
    await page.goto("/rules");
    await expect(page.getByTestId("rules-table")).toContainText(cam);
    // Undo what this dismissal taught the engine, so later tests are unaffected
    await page.waitForTimeout(7000);                       // outbox worker cycle
    await request.post(`${QDRANT}/collections/dismissed_alerts/points/delete?wait=true`,
      { data: { filter: { must: [{ key: "camera_id", match: { value: cam } }] } } });
  });

  test("alert list filters live in the URL", async ({ page, request }) => {
    const cam = `E2E_${RUN}_FILTER`;
    await postEvent(request, "dog_attack", 0.9, cam);
    await page.goto("/alerts");
    await page.getByLabel("Search alerts").fill(cam);
    await page.getByLabel("Search alerts").press("Enter");
    await expect(page).toHaveURL(new RegExp(`q=${cam}`));
    await page.getByLabel("Anomaly type", { exact: true }).selectOption("dog_attack");
    await expect(page).toHaveURL(/pipeline=dog_attack/);
    const rows = page.getByTestId("alerts-table").locator("tbody tr");
    await expect(rows).toHaveCount(1);
    await expect(rows.first()).toContainText("Dog attack");
  });

  test("real edge alerts carry a playable evidence clip", async ({ page }) => {
    const list = await page.request.get("/api/alerts?range=24h&size=50&q=lobby_cam");
    const withClip = (await list.json()).items.find((a: any) => a.media.clip_url);
    test.skip(!withClip, "edge node has not produced a clip yet");
    await page.goto(`/alerts/${withClip.alert_id}`);
    const video = page.getByTestId("evidence-video");
    await expect(video).toBeVisible();
    const clip = await page.request.get(withClip.media.clip_url);
    expect(clip.status()).toBe(200);
    expect(clip.headers()["content-type"]).toContain("video/webm");
    await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.readyState), { timeout: 15000 }).toBeGreaterThan(0);
  });

  test("cameras show live frames, and NO INPUT for unreachable sources", async ({ page }) => {
    await page.goto("/cameras");
    const grid = page.getByTestId("camera-grid");
    await expect(grid.locator("[data-camera]")).toHaveCount(3);
    // live tile shows a real frame (allow for the test video looping / reconnecting)
    await expect.poll(async () => {
      const img = grid.locator('[data-camera="lobby_cam"] img');
      return (await img.count()) ? img.first().evaluate((i: HTMLImageElement) => i.naturalWidth) : 0;
    }, { timeout: 45_000 }).toBeGreaterThan(0);
    await expect(grid.locator('[data-camera="gate_cam"]')).toContainText("NO INPUT");
  });
});

test.describe("analytics & settings", () => {
  test("every analytics view renders", async ({ page }) => {
    await page.goto("/analytics");
    await expect(page.getByText("Events processed")).toBeVisible();
    for (const tab of ["Activity", "Pipeline funnel", "Operators", "Cameras", "Confidence & what-if", "Suppression"]) {
      await page.getByRole("tab", { name: tab }).click();
      await expect(page.getByRole("tabpanel").locator("canvas, table").first()).toBeVisible();
    }
    await page.getByRole("tab", { name: "Pipeline funnel" }).click();
    await expect(page.getByTestId("funnel-table")).toContainText("All types");
  });

  test("the what-if simulator responds to the threshold slider", async ({ page }) => {
    await page.goto("/analytics");
    await page.getByRole("tab", { name: "Confidence & what-if" }).click();
    await page.getByLabel("Pipeline for confidence analysis").selectOption("violence");
    await page.locator("#whatif").fill("0.3");
    await expect(page.getByTestId("whatif-result")).toContainText("Would pass");
  });

  test("an admin threshold change reaches the engine immediately", async ({ page, request }) => {
    const before = (await (await request.get(`${ENGINE}/config`)).json()).thresholds.accident.base_threshold;
    const target = before >= 0.9 ? 0.85 : Number((before + 0.05).toFixed(2));
    await page.goto(`/settings?pipeline=accident&threshold=${target}`);
    const card = page.locator('[data-pipeline="accident"]');
    await card.getByRole("button", { name: "Save & apply" }).click();
    await expect(card.getByRole("status")).toContainText("engine reloaded");
    await expect.poll(async () => (await (await request.get(`${ENGINE}/config`)).json()).thresholds.accident.base_threshold).toBe(target);
    // restore
    const settings = await (await page.request.get("/api/settings")).json();
    const acc = settings.pipelines.find((p: any) => p.pipeline === "accident");
    await page.request.put("/api/settings/thresholds", { data: [{ pipeline: "accident", base_threshold: before,
      dedup_ttl_seconds: acc.dedup_ttl_seconds, escalation_delta: acc.escalation_delta }] });
  });
});

test.describe("design & accessibility", () => {
  test("dark mode applies and persists", async ({ page }) => {
    await page.goto("/");
    await page.getByTestId("theme-toggle").click();
    const theme = await page.evaluate(() => document.documentElement.dataset.theme);
    await page.reload();
    await expect(page.locator("html")).toHaveAttribute("data-theme", theme!);
    await page.getByTestId("theme-toggle").click();
    await expect(page.locator("html")).not.toHaveAttribute("data-theme", theme!);
  });

  test("accessible display panel toggles reduced motion and spacing", async ({ page }) => {
    await page.goto("/");
    await page.getByRole("button", { name: "Accessible display" }).click();
    await page.getByRole("switch", { name: "Reduced animations" }).click();
    await page.getByRole("switch", { name: "Adjustable spacing" }).click();
    await expect(page.locator("html")).toHaveAttribute("data-motion", "reduced");
    await expect(page.locator("html")).toHaveAttribute("data-spacing", "wide");
    await page.reload();
    await expect(page.locator("html")).toHaveAttribute("data-motion", "reduced");
    await page.getByRole("button", { name: "Accessible display" }).click();
    await page.getByRole("switch", { name: "Reduced animations" }).click();
    await page.getByRole("switch", { name: "Adjustable spacing" }).click();
  });

  test("about page lists the five makers", async ({ page }) => {
    await page.goto("/about");
    await expect(page.getByTestId("team").locator("li")).toHaveCount(5);
  });

  for (const path of ["/", "/alerts", "/cameras", "/analytics", "/rules", "/settings", "/system", "/about"]) {
    for (const scheme of ["light", "dark"] as const) {
      test(`no serious accessibility violations on ${path} (${scheme})`, async ({ page }) => {
        await page.emulateMedia({ colorScheme: scheme, reducedMotion: "reduce" });
        await page.goto(path);
        await page.waitForLoadState("networkidle").catch(() => {});
        await page.waitForTimeout(800);
        const results = await new AxeBuilder({ page }).disableRules(["region"]).analyze();
        const serious = results.violations.filter((v) => ["serious", "critical"].includes(v.impact ?? ""));
        expect(serious.map((v) => `${v.id}: ${v.nodes.slice(0, 3).map((n) => n.target.join(" ")).join(" | ")}`)).toEqual([]);
      });
    }
  }
});
