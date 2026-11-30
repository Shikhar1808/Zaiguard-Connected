import type { Tier } from "./types";

export const TIERS: Tier[] = ["CRITICAL", "HIGH", "MEDIUM", "LOW"];

export const TIER_LABEL: Record<Tier, string> = {
  CRITICAL: "Critical", HIGH: "High", MEDIUM: "Medium", LOW: "Low",
};

export function pct(v: number | null | undefined, digits = 0): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `${(v * 100).toFixed(digits)}%`;
}

export function num(v: number | null | undefined): string {
  if (v === null || v === undefined) return "—";
  return new Intl.NumberFormat().format(v);
}

export function duration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || Number.isNaN(seconds)) return "—";
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${s % 60 ? `${s % 60}s` : ""}`.trim();
  const h = Math.floor(m / 60);
  if (h < 48) return `${h}h ${m % 60 ? `${m % 60}m` : ""}`.trim();
  return `${Math.floor(h / 24)}d ${h % 24}h`;
}

export function timeAgo(iso: string | null | undefined, now: number = Date.now()): string {
  if (!iso) return "—";
  const diff = (now - new Date(iso).getTime()) / 1000;
  if (diff < 5) return "just now";
  if (diff < 60) return `${Math.floor(diff)}s ago`;
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return `${Math.floor(diff / 86400)}d ago`;
}

export function dateTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  return new Date(iso).toLocaleString(undefined, {
    day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit", second: "2-digit",
  });
}

export function shortId(id: string, n = 8): string {
  return id.length > n ? id.slice(0, n) : id;
}

/** Change vs previous period, e.g. +12% / −3% / "new". */
export function delta(current: number | null | undefined, previous: number | null | undefined): {
  text: string; direction: "up" | "down" | "flat";
} {
  if (current == null || previous == null) return { text: "—", direction: "flat" };
  if (previous === 0) return current === 0 ? { text: "±0", direction: "flat" } : { text: "new", direction: "up" };
  const d = (current - previous) / previous;
  if (Math.abs(d) < 0.005) return { text: "±0%", direction: "flat" };
  return { text: `${d > 0 ? "+" : "−"}${Math.abs(d * 100).toFixed(0)}%`, direction: d > 0 ? "up" : "down" };
}

export function hourLabel(h: number): string {
  return `${String(h).padStart(2, "0")}:00`;
}

export const DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

/** Engine suppression-rule bitmask: Mon=1 … Sun=64. */
export function daysFromMask(mask: number | null | undefined): string {
  if (!mask) return "Every day";
  const days = DAYS.filter((_, i) => mask & (1 << i));
  return days.length === 7 ? "Every day" : days.join(", ");
}

/** Hours covered by more than one time-multiplier window. */
export function overlaps(rows: { hour_start: number; hour_end: number }[]): number[] {
  const seen = new Set<number>();
  const clash = new Set<number>();
  rows.forEach((r) => {
    for (let h = r.hour_start; h <= r.hour_end; h++) {
      if (seen.has(h)) clash.add(h);
      seen.add(h);
    }
  });
  return [...clash].sort((a, b) => a - b);
}

export function isRestrictedAt(hour: number, windows: { start: number; end: number }[], restricted: boolean): boolean {
  if (!restricted) return false;
  return !windows.some((w) => (w.start <= w.end ? hour >= w.start && hour <= w.end : hour >= w.start || hour <= w.end));
}
