"use client";

import * as Tabs from "@radix-ui/react-tabs";
import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { ArrowDownRight, ArrowRight, ArrowUpRight, Minus } from "lucide-react";
import Link from "next/link";
import { useEffect, useMemo, useState } from "react";

import { PipelineTag } from "@/components/badges";
import { EChart } from "@/components/charts/EChart";
import { PageBody, PageHeader } from "@/components/shell/Page";
import { Chamfer } from "@/components/ui/Chamfer";
import { Empty, ErrorNote, Field, Select, SectionTitle, Skeleton } from "@/components/ui/controls";
import { api } from "@/lib/api";
import {
  activityChart, backlogChart, donutChart, heatmapChart, hBarChart, histogramChart, sankeyChart,
  stackedTimeChart, tierColor,
} from "@/lib/charts";
import { delta, duration, num, pct, TIERS, TIER_LABEL } from "@/lib/format";
import { useMe } from "@/lib/useMe";

const RANGES = ["24h", "7d", "30d", "90d"] as const;

function useA<T = any>(kind: string, params: Record<string, any>, enabled = true) {
  return useQuery<T>({ queryKey: ["analytics", kind, params], queryFn: () => api.analytics<T>(kind, params), enabled });
}

function Stat({ label, value, prev, current, invert = false, hint }: {
  label: string; value: string; current?: number | null; prev?: number | null; invert?: boolean; hint?: string;
}) {
  const d = delta(current, prev);
  const good = d.direction === "flat" ? null : (d.direction === "up") !== invert;
  const Icon = d.direction === "up" ? ArrowUpRight : d.direction === "down" ? ArrowDownRight : Minus;
  return (
    <Chamfer corner="tr" cut={18} soft innerClassName="on-accent p-5 h-full" className="h-full">
      <p className="text-xs font-semibold uppercase tracking-[0.12em] text-muted" title={hint}>{label}</p>
      <p className="tabular mt-2 text-[clamp(2rem,3.2vw,2.9rem)] font-light leading-none">{value}</p>
      <p className={clsx("mt-2 inline-flex items-center gap-1 text-xs font-semibold",
        good === null ? "text-muted" : good ? "text-ok" : "text-crit")}>
        <Icon size={13} /> {d.text} <span className="font-normal text-muted">vs previous period</span>
      </p>
    </Chamfer>
  );
}

const TAB = "nav-link text-[17px] font-light data-[state=active]:text-ink data-[state=active]:after:scale-x-100";

export default function AnalyticsPage() {
  const [range, setRange] = useState<(typeof RANGES)[number]>("7d");
  const [pipeline, setPipeline] = useState("");
  const params = { range, pipeline: pipeline || undefined };
  const pipelines = useQuery({ queryKey: ["pipelines"], queryFn: api.pipelines, staleTime: 300_000 });

  const summary = useA("summary", params);
  const s = summary.data?.current, p = summary.data?.previous;

  return (
    <PageBody accent="yellow">
      <PageHeader eyebrow="Analytics" title="Signal, not noise."
        lede="How much the cameras saw, how much the engine filtered, and how well alerts are handled."
        actions={
          <div className="flex flex-wrap items-end gap-4">
            <div role="radiogroup" aria-label="Time range" className="flex border-2 border-ink">
              {RANGES.map((r) => (
                <button key={r} role="radio" aria-checked={range === r} onClick={() => setRange(r)}
                        className={clsx("px-3 py-1.5 text-sm font-semibold", range === r ? "bg-ink text-bg" : "hover:bg-accent-soft")}>
                  {r}
                </button>
              ))}
            </div>
            <Field label="Anomaly type">
              <Select value={pipeline} onChange={(e) => setPipeline(e.target.value)} aria-label="Anomaly type filter">
                <option value="">All types</option>
                {pipelines.data?.map((x) => <option key={x.id} value={x.id}>{x.label}</option>)}
              </Select>
            </Field>
          </div>
        } />
      <ErrorNote error={summary.error} />

      <section aria-label="Summary" className="grid grid-cols-2 gap-4 md:grid-cols-3 xl:grid-cols-6">
        {!s ? Array.from({ length: 6 }, (_, i) => <Skeleton key={i} className="h-32" />) : <>
          <Stat label="Events processed" value={num(s.events ?? s.alerts)} current={s.events} prev={p?.events}
                hint="Raw detections received from the edge" />
          <Stat label="Alerts raised" value={num(s.alerts)} current={s.alerts} prev={p?.alerts} invert />
          <Stat label="Noise filtered" value={pct(s.noise_reduction)} current={s.noise_reduction} prev={p?.noise_reduction}
                hint="Share of events the engine dropped before reaching an operator" />
          <Stat label="Precision" value={pct(s.precision)} current={s.precision} prev={p?.precision}
                hint="Confirmed ÷ reviewed alerts" />
          <Stat label="Time to acknowledge" value={duration(s.mtta_s)} current={s.mtta_s} prev={p?.mtta_s} invert
                hint="Mean time from alert to operator decision" />
          <Stat label="Escalations" value={num(s.escalations ?? 0)} current={s.escalations} prev={p?.escalations} invert
                hint="Ongoing incidents whose confidence jumped" />
        </>}
      </section>

      <Tabs.Root defaultValue="activity" className="mt-12">
        <Tabs.List aria-label="Analytics views" className="mb-8 flex flex-wrap gap-x-7 gap-y-3 border-b border-line-soft pb-3">
          {[["activity", "Activity"], ["funnel", "Pipeline funnel"], ["operators", "Operators"], ["cameras", "Cameras"],
            ["confidence", "Confidence & what-if"], ["suppression", "Suppression"]].map(([v, l]) => (
            <Tabs.Trigger key={v} value={v} className={TAB}>{l}</Tabs.Trigger>
          ))}
        </Tabs.List>
        <Tabs.Content value="activity"><Activity params={params} /></Tabs.Content>
        <Tabs.Content value="funnel"><Funnel params={params} /></Tabs.Content>
        <Tabs.Content value="operators"><Operators params={params} /></Tabs.Content>
        <Tabs.Content value="cameras"><Cameras params={params} /></Tabs.Content>
        <Tabs.Content value="confidence"><Confidence range={range} pipelines={pipelines.data ?? []} initial={pipeline} /></Tabs.Content>
        <Tabs.Content value="suppression"><Suppression params={params} /></Tabs.Content>
      </Tabs.Root>
    </PageBody>
  );
}

function Activity({ params }: { params: any }) {
  const ts = useA("timeseries", params);
  const br = useA("breakdown", params);
  const hm = useA("heatmap", { ...params, kind: "weekday_hour" });
  return (
    <div className="grid gap-10">
      <section>
        <SectionTitle aside={<span className="text-sm text-muted">bucket: {ts.data?.bucket}</span>}>Alerts and events over time</SectionTitle>
        {ts.data ? <EChart label="Alerts by severity and events over time" height={340} deps={[ts.data]}
                           build={(p) => activityChart(ts.data.alerts, ts.data.events, p)} /> : <Skeleton className="h-80" />}
      </section>
      <div className="grid gap-10 lg:grid-cols-2">
        <section>
          <SectionTitle>By anomaly type</SectionTitle>
          {br.data?.by_pipeline.length ? <EChart label="Alerts by anomaly type" height={260} deps={[br.data]}
            build={(p) => donutChart(br.data.by_pipeline.map((x: any) => ({ name: x.meta.label, value: x.total })), p,
                                     num(br.data.by_pipeline.reduce((s: number, x: any) => s + x.total, 0)))} />
            : <Empty title="No alerts in this period" />}
        </section>
        <section>
          <SectionTitle>By severity</SectionTitle>
          {br.data ? <EChart label="Alerts by severity" height={260} deps={[br.data]}
            build={(p) => donutChart(TIERS.map((t) => ({ name: TIER_LABEL[t], value: br.data.by_tier[t] ?? 0, color: tierColor(p, t) })), p)} />
            : <Skeleton className="h-64" />}
        </section>
      </div>
      <section>
        <SectionTitle aside={<span className="text-sm text-muted">your local time</span>}>When alerts happen</SectionTitle>
        {hm.data ? <EChart label="Alerts by weekday and hour" height={300} deps={[hm.data]}
                           build={(p) => heatmapChart(hm.data.cells, hm.data.y, hm.data.max, p)} /> : <Skeleton className="h-72" />}
      </section>
    </div>
  );
}

function Funnel({ params }: { params: any }) {
  const f = useA("funnel", params);
  const drops = useA("drops", params);
  if (f.data && !f.data.available) return <Empty title="Funnel unavailable">The engine has not recorded event outcomes yet.</Empty>;
  return (
    <div className="grid gap-10">
      <section>
        <SectionTitle>From raw detection to operator</SectionTitle>
        {f.data ? <EChart label="Event flow through the alert engine's layers" height={380} deps={[f.data]}
                          build={(p) => sankeyChart(f.data.sankey.nodes, f.data.sankey.links, p)} /> : <Skeleton className="h-96" />}
      </section>
      {f.data && (
        <section className="overflow-x-auto">
          <SectionTitle>Layer by layer</SectionTitle>
          <table className="w-full min-w-[720px] text-left text-sm" data-testid="funnel-table">
            <thead><tr className="border-b border-line text-xs uppercase tracking-[0.1em] text-muted">
              <th className="py-2 pr-4">Anomaly type</th><th className="py-2 pr-4 text-right">Received</th>
              {f.data.stages.slice(1, 5).map((s: any) => <th key={s.id} className="py-2 pr-4 text-right">{s.label}</th>)}
              <th className="py-2 pr-4 text-right">Alerts</th><th className="py-2 text-right">Pass rate</th>
            </tr></thead>
            <tbody>
              {[{ pipeline: "all", meta: { label: "All types", icon: "generic" }, stages: f.data.stages }, ...f.data.per_pipeline].map((row: any) => {
                const received = row.stages[0].count, alerts = row.stages[5].count;
                return (
                  <tr key={row.pipeline} className="border-b border-line-soft">
                    <td className="py-2 pr-4">{row.pipeline === "all" ? <strong>All types</strong> : <PipelineTag meta={row.meta} />}</td>
                    <td className="tabular py-2 pr-4 text-right">{num(received)}</td>
                    {row.stages.slice(1, 5).map((s: any) => <td key={s.id} className="tabular py-2 pr-4 text-right text-muted">−{num(s.dropped)}</td>)}
                    <td className="tabular py-2 pr-4 text-right font-semibold">{num(alerts)}</td>
                    <td className="tabular py-2 text-right">{received ? pct(alerts / received) : "—"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </section>
      )}
      <section>
        <SectionTitle>Why events were filtered</SectionTitle>
        {drops.data?.series.length ? <EChart label="Dropped events by layer over time" height={280} deps={[drops.data]}
          build={(p) => stackedTimeChart(drops.data.series.map((r: any) => ({ t: r.t, key: r.layer, n: r.n })), drops.data.labels, p)} />
          : <Empty title="Nothing filtered in this period" />}
      </section>
    </div>
  );
}

function Operators({ params }: { params: any }) {
  const o = useA("operators", params);
  if (!o.data) return <Skeleton className="h-96" />;
  return (
    <div className="grid gap-10">
      <section>
        <SectionTitle>Review backlog</SectionTitle>
        <EChart label="Alerts raised, reviewed and open backlog" height={300} deps={[o.data]} build={(p) => backlogChart(o.data.backlog, p)} />
      </section>
      <div className="grid gap-10 xl:grid-cols-2">
        <section className="overflow-x-auto">
          <SectionTitle>Quality by anomaly type</SectionTitle>
          <table className="w-full text-left text-sm">
            <thead><tr className="border-b border-line text-xs uppercase tracking-[0.1em] text-muted">
              <th className="py-2">Type</th><th className="py-2 text-right">Confirmed</th><th className="py-2 text-right">Dismissed</th>
              <th className="py-2 text-right">Pending</th><th className="py-2 text-right">Precision</th><th className="py-2 text-right">Avg. ack</th></tr></thead>
            <tbody>{o.data.per_pipeline.map((r: any) => (
              <tr key={r.pipeline} className="border-b border-line-soft">
                <td className="py-2"><PipelineTag meta={r.meta} /></td>
                <td className="tabular py-2 text-right text-ok">{r.confirmed}</td><td className="tabular py-2 text-right">{r.dismissed}</td>
                <td className="tabular py-2 text-right">{r.pending}</td><td className="tabular py-2 text-right font-semibold">{pct(r.precision)}</td>
                <td className="tabular py-2 text-right">{duration(r.mtta_s)}</td>
              </tr>))}
            </tbody>
          </table>
        </section>
        <section className="overflow-x-auto">
          <SectionTitle>Operators</SectionTitle>
          {o.data.operators.length ? (
            <table className="w-full text-left text-sm">
              <thead><tr className="border-b border-line text-xs uppercase tracking-[0.1em] text-muted">
                <th className="py-2">Operator</th><th className="py-2 text-right">Confirmed</th><th className="py-2 text-right">Dismissed</th>
                <th className="py-2 text-right">Avg. response</th></tr></thead>
              <tbody>{o.data.operators.map((r: any) => (
                <tr key={r.username} className="border-b border-line-soft">
                  <td className="py-2 font-medium">{r.username}</td><td className="tabular py-2 text-right">{r.confirmed}</td>
                  <td className="tabular py-2 text-right">{r.dismissed}</td><td className="tabular py-2 text-right">{duration(r.avg_response_s)}</td>
                </tr>))}
              </tbody>
            </table>
          ) : <Empty title="No reviews yet">Decisions made in the dashboard appear here.</Empty>}
        </section>
      </div>
    </div>
  );
}

function Cameras({ params }: { params: any }) {
  const br = useA("breakdown", params);
  const hm = useA("heatmap", { ...params, kind: "camera_hour" });
  return (
    <div className="grid gap-10">
      <div className="grid gap-10 xl:grid-cols-2">
        <section>
          <SectionTitle>Busiest cameras</SectionTitle>
          {br.data?.by_camera.length ? <EChart label="Alerts and dismissals per camera" height={Math.max(220, br.data.by_camera.slice(0, 12).length * 30)}
            deps={[br.data]} build={(p) => hBarChart(br.data.by_camera.slice(0, 12).map((c: any) => ({ name: c.camera_id, value: c.alerts, secondary: c.dismissed })), p)} />
            : <Empty title="No camera activity" />}
        </section>
        <section className="overflow-x-auto">
          <SectionTitle>Camera reliability</SectionTitle>
          <table className="w-full text-left text-sm">
            <thead><tr className="border-b border-line text-xs uppercase tracking-[0.1em] text-muted">
              <th className="py-2">Camera</th><th className="py-2 text-right">Alerts</th><th className="py-2 text-right">False-positive rate</th>
              <th className="py-2 text-right">Top type</th></tr></thead>
            <tbody>{br.data?.by_camera.slice(0, 15).map((c: any) => (
              <tr key={c.camera_id} className="border-b border-line-soft">
                <td className="py-2"><Link className="hover:underline" href={`/cameras/${c.camera_id}`}>{c.camera_id}</Link></td>
                <td className="tabular py-2 text-right">{c.alerts}</td>
                <td className={clsx("tabular py-2 text-right", (c.false_positive_rate ?? 0) > 0.5 && "text-crit font-semibold")}>{pct(c.false_positive_rate)}</td>
                <td className="py-2 text-right">{c.top_pipeline?.replace(/_/g, " ")}</td>
              </tr>))}
            </tbody>
          </table>
        </section>
      </div>
      <section>
        <SectionTitle>Camera × hour</SectionTitle>
        {hm.data?.y.length ? <EChart label="Alerts by camera and hour" height={Math.max(220, hm.data.y.length * 34 + 80)} deps={[hm.data]}
                                     build={(p) => heatmapChart(hm.data.cells, hm.data.y, hm.data.max, p)} /> : <Empty title="No data" />}
      </section>
    </div>
  );
}

function Confidence({ range, pipelines, initial }: { range: string; pipelines: { id: string; label: string }[]; initial: string }) {
  const { isAdmin } = useMe();
  const [pipeline, setPipeline] = useState(initial || "");
  useEffect(() => { if (!pipeline && pipelines.length) setPipeline(initial || pipelines[0].id); }, [pipelines, pipeline, initial]);
  const hist = useA("confidence", { range, pipeline }, Boolean(pipeline));
  const base = hist.data?.base_threshold ?? null;
  const [proposed, setProposed] = useState<number | null>(null);
  useEffect(() => setProposed(base), [base, pipeline]);
  const [debounced, setDebounced] = useState<number | null>(null);
  useEffect(() => { const t = setTimeout(() => setDebounced(proposed), 300); return () => clearTimeout(t); }, [proposed]);
  const sim = useQuery({
    queryKey: ["analytics", "whatif", pipeline, debounced, range],
    queryFn: () => api.whatif({ thresholds: { [pipeline]: debounced as number } }, range),
    enabled: Boolean(pipeline && debounced),
  });
  const r = sim.data?.pipelines?.[pipeline];
  const effective = useMemo(() => hist.data?.effective_threshold ?? null, [hist.data]);

  return (
    <div className="grid gap-10 xl:grid-cols-[1.4fr_1fr]">
      <section>
        <SectionTitle aside={
          <Select value={pipeline} onChange={(e) => setPipeline(e.target.value)} aria-label="Pipeline for confidence analysis">
            {pipelines.map((x) => <option key={x.id} value={x.id}>{x.label}</option>)}
          </Select>}>Confidence distribution</SectionTitle>
        {hist.data ? <EChart label="Confidence histogram with threshold" height={320} deps={[hist.data]}
                             build={(p) => histogramChart(hist.data.bins, base, effective, p)} /> : <Skeleton className="h-80" />}
        <p className="mt-2 text-sm text-muted">Bars left of the line are mostly filtered by the sensitivity gate; the effective threshold also moves with time of day and zone risk.</p>
      </section>
      <section>
        <SectionTitle>What if the threshold changed?</SectionTitle>
        <Chamfer corner="br" cut={22} innerClassName="on-accent p-6">
          <label htmlFor="whatif" className="text-sm font-semibold">Base threshold for {pipelines.find((x) => x.id === pipeline)?.label ?? "…"}</label>
          <div className="mt-3 flex items-center gap-4">
            <input id="whatif" type="range" min={0.3} max={0.99} step={0.01} value={proposed ?? 0.7}
                   onChange={(e) => setProposed(Number(e.target.value))} className="flex-1 accent-[var(--accent-ink)]" />
            <span className="tabular w-14 text-right font-display text-2xl">{(proposed ?? 0).toFixed(2)}</span>
          </div>
          <p className="mt-1 text-xs text-muted">Current: {base?.toFixed(2) ?? "—"}</p>
          {r ? (
            <dl className="mt-6 grid grid-cols-2 gap-4" data-testid="whatif-result">
              <div><dt className="text-xs uppercase tracking-[0.1em] text-muted">Pass the gate now</dt><dd className="tabular text-3xl font-light">{num(r.pass_now)}</dd></div>
              <div><dt className="text-xs uppercase tracking-[0.1em] text-muted">Would pass</dt>
                <dd className={clsx("tabular text-3xl font-light", r.delta > 0 ? "text-crit" : r.delta < 0 ? "text-ok" : "")}>
                  {num(r.pass_proposed)} <span className="text-base">({r.delta > 0 ? "+" : ""}{r.delta})</span></dd></div>
              <div className="col-span-2 text-sm">Estimated alerts in this period: <strong>{num(r.estimated_alerts)}</strong> (actual: {num(r.alerts_now)}) from {num(r.events)} events.</div>
            </dl>
          ) : <p className="mt-6 text-sm text-muted">{sim.isFetching ? "Simulating…" : "No events recorded for this type in the period."}</p>}
          <p className="mt-4 text-xs text-muted">{sim.data?.note}</p>
          {isAdmin && proposed !== base && (
            <Link href={`/settings?pipeline=${pipeline}&threshold=${proposed?.toFixed(2)}`} className="mt-4 inline-flex items-center gap-1 text-sm font-semibold hover:underline">
              Apply in settings <ArrowRight size={14} />
            </Link>
          )}
        </Chamfer>
      </section>
    </div>
  );
}

function Suppression({ params }: { params: any }) {
  const s = useA("suppression", params);
  if (!s.data) return <Skeleton className="h-96" />;
  const d = s.data;
  const byLayer: Record<string, number> = {};
  d.by_layer.forEach((r: any) => { byLayer[r.layer] = (byLayer[r.layer] ?? 0) + r.n; });
  return (
    <div className="grid gap-10">
      <section className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Chamfer corner="tr" cut={18} soft innerClassName="on-accent p-5"><p className="text-xs uppercase tracking-[0.12em] text-muted">Rule-suppressed</p><p className="text-4xl font-light">{num(byLayer["4a_exact_rules"] ?? 0)}</p></Chamfer>
        <Chamfer corner="tr" cut={18} soft innerClassName="on-accent p-5"><p className="text-xs uppercase tracking-[0.12em] text-muted">Pattern-suppressed</p><p className="text-4xl font-light">{num(byLayer["4b_semantic"] ?? 0)}</p></Chamfer>
        <Chamfer corner="tr" cut={18} soft innerClassName="on-accent p-5"><p className="text-xs uppercase tracking-[0.12em] text-muted">Near-miss alerts</p><p className="text-4xl font-light">{num(d.near_miss_alerts)}</p><p className="text-xs text-muted">≥ 80% similar to a dismissed alert</p></Chamfer>
        <Chamfer corner="tr" cut={18} soft innerClassName="on-accent p-5"><p className="text-xs uppercase tracking-[0.12em] text-muted">Active rules</p><p className="text-4xl font-light">{num(d.rules.reduce((a: number, r: any) => a + r.active, 0))}</p>
          <Link href="/rules" className="text-xs font-semibold hover:underline">Manage rules</Link></Chamfer>
      </section>
      <div className="grid gap-10 xl:grid-cols-2">
        <section>
          <SectionTitle>Similarity of raised alerts to dismissed ones</SectionTitle>
          <EChart label="Similarity score distribution" height={260} deps={[d]}
                  build={(p) => hBarChart(d.similarity_bins.map((b: any) => ({ name: `${b.from.toFixed(1)}–${b.to.toFixed(1)}`, value: b.n })), p, ["Alerts", ""])} />
        </section>
        <section>
          <SectionTitle>Most suppressed cameras</SectionTitle>
          {d.top_cameras.length ? <EChart label="Suppressed events per camera" height={260} deps={[d]}
            build={(p) => hBarChart(d.top_cameras.map((c: any) => ({ name: c.camera_id, value: c.n })), p, ["Suppressed", ""])} />
            : <Empty title="Nothing suppressed in this period" />}
        </section>
      </div>
    </div>
  );
}
