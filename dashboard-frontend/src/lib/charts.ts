/**
 * ECharts option builders. Pure functions of (data, palette) so they are
 * unit-tested without a browser; EChart.tsx reads the palette from the
 * current theme's CSS variables and re-renders when the theme changes.
 */
import { TIERS, hourLabel } from "./format";
import type { Tier } from "./types";

export interface Palette {
  ink: string; ink2: string; muted: string; line: string; lineSoft: string; bg: string; surface: string;
  surface2: string; crit: string; high: string; med: string; low: string; ok: string;
  teal: string; mint: string; slate: string; pink: string; pink2: string; brown: string; yellow: string;
  accentBg: string; accentInk: string; font: string;
  cat: string[];          // category colours --c1..--c8
}

export const FALLBACK_PALETTE: Palette = {
  ink: "#1e1e1b", ink2: "#4f4d48", muted: "#7a7a76", line: "#1e1e1b", lineSoft: "rgba(30,30,27,.14)",
  bg: "#faf8f4", surface: "#faf8f4", surface2: "#f1eee7", crit: "#a11f15", high: "#8a3f08", med: "#664e00",
  low: "#02484f", ok: "#17613d", teal: "#02484f", mint: "#c9ead9", slate: "#1a3d59", pink: "#ffdae1",
  pink2: "#fea5b5", brown: "#54423c", yellow: "#fbeeb5", accentBg: "#faf8f4", accentInk: "#1e1e1b",
  font: "Manrope, system-ui, sans-serif",
  cat: ["#1a3d59", "#f07f95", "#b85a12", "#02484f", "#8a6a00", "#54423c", "#6b7fa8", "#4f4d48"],
};

export function readPalette(el?: Element | null): Palette {
  if (typeof window === "undefined") return FALLBACK_PALETTE;
  const cs = getComputedStyle(el ?? document.documentElement);
  const v = (name: string, fb: string) => cs.getPropertyValue(name).trim() || fb;
  const f = FALLBACK_PALETTE;
  return {
    ink: v("--ink", f.ink), ink2: v("--ink-2", f.ink2), muted: v("--muted", f.muted), line: v("--line", f.line),
    lineSoft: v("--line-soft", f.lineSoft), bg: v("--bg", f.bg), surface: v("--surface", f.surface),
    surface2: v("--surface-2", f.surface2), crit: v("--crit", f.crit), high: v("--high", f.high),
    med: v("--med", f.med), low: v("--low", f.low), ok: v("--ok", f.ok), teal: v("--teal", f.teal),
    mint: v("--mint", f.mint), slate: v("--slate", f.slate), pink: v("--pink", f.pink),
    pink2: v("--pink-2", f.pink2), brown: v("--brown", f.brown), yellow: v("--yellow", f.yellow),
    accentBg: v("--accent-bg", f.accentBg), accentInk: v("--accent-ink", f.accentInk),
    font: getComputedStyle(document.body).fontFamily || f.font,
    cat: f.cat.map((fb, i) => v(`--c${i + 1}`, fb)),
  };
}

/** Main series colour on a page: its accent ink, or the first category colour. */
export function primary(p: Palette): string {
  return p.accentInk === p.ink ? p.cat[0] : p.accentInk;
}

export function tierColor(p: Palette, tier: Tier): string {
  return { CRITICAL: p.crit, HIGH: p.high, MEDIUM: p.med, LOW: p.low }[tier];
}

/** Distinct, theme-aware colours for pipelines / categories. */
export function seriesColors(p: Palette): string[] {
  return p.cat;
}

function base(p: Palette) {
  return {
    backgroundColor: "transparent",
    textStyle: { fontFamily: p.font, color: p.ink2 },
    animationDuration: 500,
    tooltip: {
      backgroundColor: p.surface, borderColor: p.line, borderWidth: 1, padding: [8, 12],
      textStyle: { color: p.ink, fontFamily: p.font, fontSize: 12 }, extraCssText: "border-radius:0;box-shadow:none;",
    },
    legend: { textStyle: { color: p.ink2, fontFamily: p.font }, icon: "rect", itemWidth: 10, itemHeight: 10, top: 0 },
    grid: { left: 8, right: 16, top: 36, bottom: 8, containLabel: true },
  };
}

const axisCommon = (p: Palette) => ({
  axisLine: { lineStyle: { color: p.lineSoft } },
  axisTick: { show: false },
  axisLabel: { color: p.muted, fontFamily: p.font, fontSize: 11 },
  splitLine: { lineStyle: { color: p.lineSoft, type: "dashed" as const } },
});

export function activityChart(
  alerts: { t: string; tier: Tier; n: number }[],
  events: { t: string; received: number; dropped: number }[],
  p: Palette,
) {
  const times = Array.from(new Set([...alerts.map((a) => a.t), ...events.map((e) => e.t)])).sort();
  const byTier = (tier: Tier) => times.map((t) => alerts.filter((a) => a.t === t && a.tier === tier)
    .reduce((s, a) => s + a.n, 0));
  const hasEvents = events.length > 0;
  return {
    ...base(p),
    tooltip: { ...base(p).tooltip, trigger: "axis" },
    xAxis: { type: "category", data: times.map((t) => new Date(t).toLocaleString(undefined,
      { month: "short", day: "2-digit", hour: "2-digit", minute: "2-digit" })), ...axisCommon(p),
      splitLine: { show: false } },
    yAxis: [
      { type: "value", name: "Alerts", nameTextStyle: { color: p.muted }, minInterval: 1, ...axisCommon(p) },
      ...(hasEvents ? [{ type: "value", name: "Events", nameTextStyle: { color: p.muted }, minInterval: 1,
                          ...axisCommon(p), splitLine: { show: false } }] : []),
    ],
    series: [
      ...TIERS.map((tier) => ({
        name: tier[0] + tier.slice(1).toLowerCase(), type: "bar", stack: "alerts", barMaxWidth: 22,
        itemStyle: { color: tierColor(p, tier) }, emphasis: { focus: "series" }, data: byTier(tier),
      })),
      ...(hasEvents ? [
        { name: "Events received", type: "line", yAxisIndex: 1, smooth: 0.3, symbol: "none",
          lineStyle: { color: p.ink, width: 1.5 }, itemStyle: { color: p.ink },
          data: times.map((t) => events.find((e) => e.t === t)?.received ?? 0) },
        { name: "Filtered out", type: "line", yAxisIndex: 1, smooth: 0.3, symbol: "none",
          lineStyle: { color: p.muted, width: 1.5, type: "dashed" }, itemStyle: { color: p.muted },
          data: times.map((t) => events.find((e) => e.t === t)?.dropped ?? 0) },
      ] : []),
    ],
  };
}

export function donutChart(items: { name: string; value: number; color?: string }[], p: Palette, center = "") {
  const colors = seriesColors(p);
  return {
    ...base(p),
    tooltip: { ...base(p).tooltip, trigger: "item", formatter: "{b}: {c} ({d}%)" },
    legend: { ...base(p).legend, orient: "vertical", right: 0, top: "middle" },
    title: { text: center, left: "34%", top: "center", textAlign: "center",
             textStyle: { color: p.ink, fontSize: 26, fontWeight: 300, fontFamily: p.font } },
    series: [{
      type: "pie", radius: ["58%", "80%"], center: ["35%", "50%"], avoidLabelOverlap: true,
      label: { show: false }, itemStyle: { borderColor: p.surface, borderWidth: 2 },
      data: items.map((it, i) => ({ ...it, itemStyle: { color: it.color ?? colors[i % colors.length] } })),
    }],
  };
}

export function heatmapChart(cells: { x: number; y: number | string; n: number }[], yLabels: string[], max: number, p: Palette) {
  const yIndex = (y: number | string) => (typeof y === "number" ? y : yLabels.indexOf(y));
  return {
    ...base(p),
    grid: { left: 8, right: 16, top: 8, bottom: 52, containLabel: true },
    tooltip: { ...base(p).tooltip, formatter: (o: any) =>
      `${yLabels[o.value[1]]} · ${hourLabel(o.value[0])}<br/><b>${o.value[2]}</b> alert${o.value[2] === 1 ? "" : "s"}` },
    xAxis: { type: "category", data: Array.from({ length: 24 }, (_, h) => hourLabel(h)), ...axisCommon(p),
             splitArea: { show: false }, axisLabel: { ...axisCommon(p).axisLabel, interval: 2 } },
    yAxis: { type: "category", data: yLabels, ...axisCommon(p), splitLine: { show: false } },
    visualMap: { min: 0, max: Math.max(1, max), calculable: true, orient: "horizontal", left: "center", bottom: 0,
                 itemHeight: 140, textStyle: { color: p.muted }, inRange: { color: [p.surface2, p.accentInk] } },
    series: [{
      type: "heatmap", data: cells.map((c) => [c.x, yIndex(c.y), c.n]),
      itemStyle: { borderColor: p.surface, borderWidth: 2 }, emphasis: { itemStyle: { borderColor: p.ink, borderWidth: 1 } },
    }],
  };
}

export function sankeyChart(nodes: { name: string }[], links: { source: string; target: string; value: number }[], p: Palette) {
  const color = (name: string) => {
    if (TIERS.includes(name as Tier)) return tierColor(p, name as Tier);
    if (/suppressed|Duplicates|Below/.test(name)) return p.muted;
    if (name === "Alerts raised") return p.ink;
    return primary(p);
  };
  return {
    ...base(p),
    tooltip: { ...base(p).tooltip, trigger: "item" },
    series: [{
      type: "sankey", left: 8, right: 110, top: 12, bottom: 12, nodeWidth: 12, nodeGap: 14, draggable: false,
      emphasis: { focus: "adjacency" },
      data: nodes.map((n) => ({ ...n, itemStyle: { color: color(n.name), borderWidth: 0 } })),
      links, lineStyle: { color: "gradient", opacity: 0.28, curveness: 0.5 },
      label: { color: p.ink, fontFamily: p.font, fontSize: 12 },
    }],
  };
}

export function histogramChart(
  bins: { from: number; to: number; alert: number; below_threshold: number; suppressed: number }[],
  baseThreshold: number | null, effective: { lo: number | null; hi: number | null } | null, p: Palette,
) {
  const labels = bins.map((b) => b.from.toFixed(2));
  const marks: any[] = [];
  if (baseThreshold != null) marks.push({ xAxis: Math.min(bins.length - 1, Math.floor(baseThreshold * bins.length)),
    label: { formatter: `base ${baseThreshold.toFixed(2)}`, color: p.ink }, lineStyle: { color: p.ink, type: "solid", width: 1.5 } });
  return {
    ...base(p),
    tooltip: { ...base(p).tooltip, trigger: "axis" },
    xAxis: { type: "category", data: labels, name: "confidence", nameLocation: "middle", nameGap: 26,
             nameTextStyle: { color: p.muted }, ...axisCommon(p), splitLine: { show: false } },
    yAxis: { type: "value", minInterval: 1, ...axisCommon(p) },
    series: [
      { name: "Raised as alert", type: "bar", stack: "c", itemStyle: { color: primary(p) },
        data: bins.map((b) => b.alert), markLine: { symbol: "none", data: marks, silent: true } },
      { name: "Below threshold", type: "bar", stack: "c", itemStyle: { color: p.muted }, data: bins.map((b) => b.below_threshold) },
      { name: "Suppressed", type: "bar", stack: "c", itemStyle: { color: p.pink2 }, data: bins.map((b) => b.suppressed) },
    ],
    graphic: effective?.lo != null ? [{ type: "text", right: 16, top: 4, style: {
      text: `effective threshold ${effective.lo.toFixed(2)}–${(effective.hi ?? effective.lo).toFixed(2)}`,
      fill: p.muted, font: `12px ${p.font}` } }] : [],
  };
}

export function stackedTimeChart(
  rows: { t: string; key: string; n: number }[], labels: Record<string, string>, p: Palette, area = true,
) {
  const times = Array.from(new Set(rows.map((r) => r.t))).sort();
  const keys = Array.from(new Set(rows.map((r) => r.key)));
  const colors = [p.muted, p.high, p.slate, p.pink2, p.brown];
  return {
    ...base(p),
    tooltip: { ...base(p).tooltip, trigger: "axis" },
    xAxis: { type: "category", boundaryGap: false, data: times.map((t) => new Date(t).toLocaleString(undefined,
      { month: "short", day: "2-digit", hour: "2-digit" })), ...axisCommon(p), splitLine: { show: false } },
    yAxis: { type: "value", minInterval: 1, ...axisCommon(p) },
    series: keys.map((k, i) => ({
      name: labels[k] ?? k, type: "line", stack: "s", smooth: 0.25, symbol: "none",
      areaStyle: area ? { opacity: 0.35 } : undefined, lineStyle: { width: 1.5 },
      itemStyle: { color: colors[i % colors.length] },
      data: times.map((t) => rows.filter((r) => r.t === t && r.key === k).reduce((s, r) => s + r.n, 0)),
    })),
  };
}

export function backlogChart(rows: { t: string; created: number; reviewed: number; open: number }[], p: Palette) {
  const x = rows.map((r) => new Date(r.t).toLocaleString(undefined, { month: "short", day: "2-digit", hour: "2-digit" }));
  return {
    ...base(p),
    tooltip: { ...base(p).tooltip, trigger: "axis" },
    xAxis: { type: "category", data: x, ...axisCommon(p), splitLine: { show: false } },
    yAxis: { type: "value", minInterval: 1, ...axisCommon(p) },
    series: [
      { name: "Raised", type: "bar", barMaxWidth: 14, itemStyle: { color: p.lineSoft }, data: rows.map((r) => r.created) },
      { name: "Reviewed", type: "bar", barMaxWidth: 14, itemStyle: { color: p.ok }, data: rows.map((r) => r.reviewed) },
      { name: "Open backlog", type: "line", smooth: 0.3, symbol: "circle", symbolSize: 5,
        lineStyle: { color: p.crit, width: 2 }, itemStyle: { color: p.crit }, data: rows.map((r) => r.open) },
    ],
  };
}

export function hBarChart(items: { name: string; value: number; secondary?: number }[], p: Palette,
                          names: [string, string] = ["Alerts", "Dismissed"]) {
  const sorted = [...items].sort((a, b) => a.value - b.value);
  return {
    ...base(p),
    grid: { ...base(p).grid, left: 8 },
    tooltip: { ...base(p).tooltip, trigger: "axis", axisPointer: { type: "shadow" } },
    xAxis: { type: "value", minInterval: 1, ...axisCommon(p) },
    yAxis: { type: "category", data: sorted.map((i) => i.name), ...axisCommon(p), splitLine: { show: false } },
    series: [
      { name: names[0], type: "bar", barMaxWidth: 14, itemStyle: { color: primary(p) },
        data: sorted.map((i) => i.value) },
      ...(sorted.some((i) => i.secondary != null) ? [{ name: names[1], type: "bar", barMaxWidth: 14,
        itemStyle: { color: p.pink2 }, data: sorted.map((i) => i.secondary ?? 0) }] : []),
    ],
  };
}

export function hourlyBars(hourly: { hour: number; n: number }[], p: Palette, restrictedHours: boolean[]) {
  return {
    ...base(p),
    grid: { left: 4, right: 4, top: 8, bottom: 4, containLabel: true },
    tooltip: { ...base(p).tooltip, trigger: "axis" },
    xAxis: { type: "category", data: Array.from({ length: 24 }, (_, h) => hourLabel(h)), ...axisCommon(p),
             axisLabel: { ...axisCommon(p).axisLabel, interval: 3 }, splitLine: { show: false } },
    yAxis: { type: "value", minInterval: 1, ...axisCommon(p) },
    series: [{ name: "Alerts", type: "bar", barMaxWidth: 12,
      data: Array.from({ length: 24 }, (_, h) => ({
        value: hourly.find((x) => x.hour === h)?.n ?? 0,
        itemStyle: { color: restrictedHours[h] ? p.crit : primary(p) },
      })) }],
  };
}
