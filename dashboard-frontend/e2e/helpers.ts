import { expect, type APIRequestContext, type Page } from "@playwright/test";

export const ENGINE = process.env.ENGINE_URL || "http://127.0.0.1:18000";
export const ADMIN_PASSWORD = process.env.ADMIN_PASSWORD || "zaiguard-admin";
export const QDRANT = process.env.QDRANT_URL || "http://127.0.0.1:56333";
export const RUN = Math.random().toString(36).slice(2, 7).toUpperCase();

/** Post a detection to the alert engine exactly as an edge node does. */
export async function postEvent(request: APIRequestContext, pipeline: string, conf: number, camera: string,
                                zone = "default"): Promise<any> {
  const r = await request.post(`${ENGINE}/events`, { data: {
    pipeline, raw_confidence: conf, camera_id: camera, zone_id: zone, zone_label: "E2E zone",
    timestamp: new Date().toISOString(), involved_ids: [1],
  } });
  expect(r.ok()).toBeTruthy();
  return (await r.json()).alert;
}

export async function login(page: Page, username: string, password: string) {
  await page.goto("/login");
  await page.getByLabel("Username", { exact: true }).fill(username);
  await page.getByLabel("Password", { exact: true }).fill(password);
  await page.getByRole("button", { name: /sign in/i }).click();
}
