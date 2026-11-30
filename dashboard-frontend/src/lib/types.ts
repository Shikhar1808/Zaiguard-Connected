export type Tier = "CRITICAL" | "HIGH" | "MEDIUM" | "LOW";
export type ReviewStatus = "pending" | "confirmed" | "dismissed";
export type Role = "admin" | "operator";

export interface PipelineMeta {
  id: string;
  label: string;
  short: string;
  icon: string;
  accent: string;
  description: string;
  prototype_event: string;
  edge_enabled?: boolean | null;
}

export interface Alert {
  alert_id: string;
  pipeline: string;
  tier: Tier;
  camera_id: string;
  zone_id: string;
  zone_label: string;
  raw_confidence: number;
  effective_conf: number;
  timestamp: string;
  evidence_frame_ref: string | null;
  involved_ids: number[] | null;
  suppression_score: number | null;
  operator_action: "confirmed" | "dismissed" | null;
  action_at: string | null;
  status: ReviewStatus;
  pipeline_meta: PipelineMeta;
  media: { snapshot_url: string | null; clip_url: string | null; clip_type: string | null; prototype_alert_id: string | null };
}

export interface AlertDetail extends Alert {
  engine: { effective_threshold?: number; is_escalation?: boolean; received_at?: string };
  prototype: Record<string, any> | null;
  related: Alert[];
  review: { at: string; username: string; action: string; details: Record<string, unknown> }[];
}

export interface Page<T> { items: T[]; total: number; page: number; size: number; pages: number }

export interface Me { username: string; display_name: string; role: Role }

export interface Overview {
  kpis: {
    alerts_today: number; alerts_24h: number; pending: number; open_urgent: number; open_critical: number;
    confirmed_24h: number; dismissed_24h: number; cameras_online: number; cameras_total: number;
    prototype_running: boolean;
  };
  series: { t: string; tier: Tier; n: number }[];
  recent: Alert[];
  by_pipeline: { pipeline: string; n: number; meta: PipelineMeta }[];
  pipeline_layers: { id: string; label: string; hint: string; count: number }[];
}

export interface Camera {
  camera_id: string; label: string; enabled: boolean; source_kind: string; fps_cap: number | null;
  resolution: (number | null)[]; restricted: boolean;
  allowed_windows: { start: number; end: number; label: string }[];
  status: string; restricted_now: boolean; frame_url: string | null;
  live: { fps?: number; person_count?: number; dog_count?: number; track_count?: number; last_frame_at?: number };
  alerts_24h?: number; pending?: number; last_alert_at?: string | null;
}

export interface CameraDetail extends Camera {
  hourly: { hour: number; n: number }[];
  by_pipeline: { pipeline: string; n: number }[];
  recent: Alert[];
}

export interface Health {
  backend: { ok: boolean; version: string; live_clients: number; live_listener: boolean };
  database: { ok: boolean };
  engine: { ok: boolean; latency_ms: number; status?: string; services?: Record<string, boolean>; detail?: string };
  prototype: { running: boolean; status_age_s: number | null; cameras: number };
  model: { present: boolean; updated_at: string | null; size_bytes?: number };
  totals: { alerts: number; active_rules: number };
}

export interface PipelineSettings {
  pipeline: string; base_threshold: number; dedup_ttl_seconds: number; escalation_delta: number;
  meta: PipelineMeta; tiers: { min_confidence: number; tier: Tier }[]; similarity_threshold: number | null;
}

export interface SettingsData {
  pipelines: PipelineSettings[];
  zones: { zone_id: string; zone_label: string; risk_multiplier: number }[];
  time_multipliers: { hour_start: number; hour_end: number; multiplier: number; label: string | null }[];
  changes: { at: string; username: string; action: string; target: string | null; details: any }[];
}

export interface Rule {
  id: string; camera_id: string; zone_id: string | null; pipeline: string; hour_start: number | null;
  hour_end: number | null; days_mask: number | null; created_at: string; expires_at: string | null;
  source: string; active: boolean; pipeline_meta: PipelineMeta;
}

export interface User {
  id: number; username: string; display_name: string; role: Role; active: boolean;
  created_at: string; last_login_at: string | null;
}

export type LiveMessage =
  | { type: "hello"; user: string }
  | { type: "pong" }
  | { type: "alert.created" | "alert.updated"; alert: Omit<Alert, "status" | "pipeline_meta" | "media"> }
  | { type: "cameras.status"; running: boolean; cameras: any[] }
  | { type: "health"; engine: Health["engine"]; prototype_running: boolean };
