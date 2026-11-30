/**
 * Typed client for dashboard-backend. All calls go to same-origin /api/*
 * (proxied by next.config.ts), so the httpOnly session cookie just works.
 */
import type {
  Alert, AlertDetail, Camera, CameraDetail, Health, Me, Overview, Page, PipelineMeta,
  Rule, SettingsData, User,
} from "./types";

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

type Query = Record<string, string | number | boolean | null | undefined>;

export function qs(params: Query = {}): string {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== "") p.set(k, String(v));
  }
  const s = p.toString();
  return s ? `?${s}` : "";
}

export function browserTz(): string {
  try { return Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC"; } catch { return "UTC"; }
}

export async function request<T>(path: string, init: RequestInit & { json?: unknown } = {}): Promise<T> {
  const { json, headers, ...rest } = init;
  const res = await fetch(path, {
    credentials: "include",
    ...rest,
    headers: { ...(json !== undefined ? { "Content-Type": "application/json" } : {}), ...headers },
    body: json !== undefined ? JSON.stringify(json) : rest.body,
  });
  if (res.status === 401 && typeof window !== "undefined" && !window.location.pathname.startsWith("/login")) {
    const next = encodeURIComponent(window.location.pathname + window.location.search);
    window.location.assign(`/login?next=${next}`);
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail
        : Array.isArray(body.detail) ? body.detail.map((d: any) => d.msg).join("; ") : detail;
    } catch { /* not JSON */ }
    throw new ApiError(res.status, detail || `Request failed (${res.status})`);
  }
  if (res.status === 204) return undefined as T;
  const type = res.headers.get("content-type") || "";
  return (type.includes("application/json") ? res.json() : res.text()) as Promise<T>;
}

export interface AlertQuery extends Query {
  range?: string; pipeline?: string; tier?: string; camera?: string; status?: string; q?: string;
  sort?: string; page?: number; size?: number;
}

export const api = {
  login: (username: string, password: string) => request<Me>("/api/auth/login", { method: "POST", json: { username, password } }),
  logout: () => request<{ ok: boolean }>("/api/auth/logout", { method: "POST" }),
  me: () => request<Me>("/api/auth/me"),

  overview: () => request<Overview>("/api/overview"),
  pipelines: () => request<PipelineMeta[]>("/api/meta/pipelines"),
  alerts: (q: AlertQuery) => request<Page<Alert>>(`/api/alerts${qs(q)}`),
  alert: (id: string) => request<AlertDetail>(`/api/alerts/${encodeURIComponent(id)}`),
  feedback: (id: string, action: "confirm" | "dismiss", permanent = false) =>
    request<{ alert: Alert }>(`/api/alerts/${encodeURIComponent(id)}/feedback`, { method: "POST", json: { action, permanent } }),
  exportUrl: (q: AlertQuery) => `/api/alerts/export.csv${qs(q)}`,

  cameras: () => request<{ prototype_running: boolean; status_age_s: number | null; cameras: Camera[] }>("/api/cameras"),
  camera: (id: string) => request<CameraDetail>(`/api/cameras/${encodeURIComponent(id)}${qs({ tz: browserTz() })}`),

  analytics: <T = any>(kind: string, q: Query = {}) =>
    request<T>(`/api/analytics/${kind}${qs({ tz: browserTz(), ...q })}`),
  whatif: (body: { thresholds?: Record<string, number>; zone_multipliers?: Record<string, number> }, range = "7d") =>
    request<any>(`/api/analytics/whatif${qs({ range })}`, { method: "POST", json: body }),

  settings: () => request<SettingsData>("/api/settings"),
  putThresholds: (rows: { pipeline: string; base_threshold: number; dedup_ttl_seconds: number; escalation_delta: number }[]) =>
    request<{ engine_reloaded: boolean }>("/api/settings/thresholds", { method: "PUT", json: rows }),
  putTiers: (pipeline: string, rules: { min_confidence: number; tier: string }[]) =>
    request<{ engine_reloaded: boolean }>("/api/settings/tiers", { method: "PUT", json: { pipeline, rules } }),
  putZones: (zones: { zone_id: string; zone_label: string; risk_multiplier: number }[]) =>
    request<{ engine_reloaded: boolean }>("/api/settings/zones", { method: "PUT", json: zones }),
  deleteZone: (id: string) => request(`/api/settings/zones/${encodeURIComponent(id)}`, { method: "DELETE" }),
  putTimeMultipliers: (rows: { hour_start: number; hour_end: number; multiplier: number; label: string }[]) =>
    request<{ engine_reloaded: boolean }>("/api/settings/time-multipliers", { method: "PUT", json: rows }),
  putSimilarity: (rows: { pipeline: string; similarity_threshold: number }[]) =>
    request<{ engine_reloaded: boolean }>("/api/settings/similarity", { method: "PUT", json: rows }),

  rules: (includeExpired = false) => request<Rule[]>(`/api/rules${qs({ include_expired: includeExpired })}`),
  createRule: (body: Record<string, unknown>) => request<Rule>("/api/rules", { method: "POST", json: body }),
  expireRule: (id: string) => request<Rule>(`/api/rules/${id}/expire`, { method: "POST" }),
  deleteRule: (id: string) => request(`/api/rules/${id}`, { method: "DELETE" }),

  users: () => request<User[]>("/api/users"),
  createUser: (body: { username: string; display_name: string; password: string; role: string }) =>
    request<User>("/api/users", { method: "POST", json: body }),
  updateUser: (id: number, body: Partial<{ display_name: string; password: string; role: string; active: boolean }>) =>
    request<User>(`/api/users/${id}`, { method: "PATCH", json: body }),
  deleteUser: (id: number) => request(`/api/users/${id}`, { method: "DELETE" }),

  health: () => request<Health>("/api/system/health"),
};
