"use client";

import { useQuery } from "@tanstack/react-query";
import { ArrowRight, Filter, Gauge, Layers, ShieldCheck, Sparkles, Waves } from "lucide-react";
import Link from "next/link";

import { AlertRowCompact, Kpi } from "@/components/alerts/AlertItems";
import { EChart } from "@/components/charts/EChart";
import { PipelineIcon } from "@/components/icons";
import { PageBody, PageHeader } from "@/components/shell/Page";
import { Chamfer } from "@/components/ui/Chamfer";
import { Empty, ErrorNote, SectionTitle, Skeleton } from "@/components/ui/controls";
import { api } from "@/lib/api";
import { activityChart, donutChart } from "@/lib/charts";
import { num } from "@/lib/format";

const LAYER_ICONS: Record<string, React.ReactNode> = {
  received: <Waves size={22} />, "1_threshold_gate": <Gauge size={22} />, "3_dedup": <Layers size={22} />,
  "4a_exact_rules": <Filter size={22} />, "4b_semantic": <Sparkles size={22} />, alert: <ShieldCheck size={22} />,
};

export default function OverviewPage() {
  const q = useQuery({ queryKey: ["overview"], queryFn: api.overview, refetchInterval: 30_000 });
  const pipelines = useQuery({ queryKey: ["pipelines"], queryFn: api.pipelines, staleTime: 300_000 });
  const o = q.data;
  const k = o?.kpis;

  return (
    <PageBody>
      <PageHeader
        eyebrow="Overview"
        title={<>Calm, until<br />it matters.</>}
        lede={k ? (k.pending ? `${num(k.pending)} alert${k.pending === 1 ? "" : "s"} waiting for review${k.open_critical ? ` — ${k.open_critical} critical` : ""}.`
                              : "Nothing is waiting for review. Every alert has been handled.")
                : "Live status of every camera, alert and filtering layer."}
        actions={<Link href="/alerts?status=pending" className="inline-flex items-center gap-2 font-semibold underline-offset-4 hover:underline">
          Review queue <ArrowRight size={16} /></Link>}
      />
      <ErrorNote error={q.error} />

      <section aria-label="Key figures" className="grid grid-cols-2 gap-4 lg:grid-cols-5">
        {!k ? Array.from({ length: 5 }, (_, i) => <Skeleton key={i} className="h-36" />) : <>
          <Kpi testId="kpi-today" label="Alerts today" value={num(k.alerts_today)} sub={`${num(k.alerts_24h)} in the last 24 h`} />
          <Kpi testId="kpi-urgent" label="Open critical / high" value={num(k.open_urgent)} tone={k.open_urgent ? "crit" : undefined}
               sub={k.open_critical ? `${k.open_critical} critical` : "none critical"} />
          <Kpi testId="kpi-pending" label="Pending review" value={num(k.pending)}
               sub={`${num(k.confirmed_24h)} confirmed · ${num(k.dismissed_24h)} dismissed (24 h)`} />
          <Kpi testId="kpi-cameras" label="Cameras online" value={<>{k.cameras_online}<span className="text-muted">/{k.cameras_total}</span></>}
               sub={k.prototype_running ? "Edge node running" : "Edge node offline"} tone={k.prototype_running ? undefined : "muted"} />
          <Kpi testId="kpi-handled" label="Handled (24 h)" value={num(k.confirmed_24h + k.dismissed_24h)}
               sub="Operator decisions" tone="ok" />
        </>}
      </section>

      <section className="mt-12 grid gap-8 xl:grid-cols-[1.6fr_1fr]">
        <div>
          <SectionTitle>Last 24 hours</SectionTitle>
          {o ? (
            <EChart label="Alerts in the last 24 hours by severity" height={320} deps={[o.series]}
                    build={(p) => activityChart(o.series, [], p)} />
          ) : <Skeleton className="h-80" />}
        </div>
        <div>
          <SectionTitle aside={<Link href="/alerts" className="text-sm font-semibold hover:underline">All alerts</Link>}>
            Latest alerts
          </SectionTitle>
          {o && o.recent.length === 0 && <Empty title="No alerts yet">Alerts from the edge cameras will appear here live.</Empty>}
          <div className="divide-y divide-line-soft" data-testid="recent-alerts">
            {o?.recent.map((a) => <AlertRowCompact key={a.alert_id} a={a} />)}
          </div>
        </div>
      </section>

      <section className="mt-14">
        <SectionTitle aside={<span className="text-sm text-muted">last 24 h</span>}>How every event was decided</SectionTitle>
        <ol className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6" data-testid="pipeline-layers">
          {(o?.pipeline_layers ?? []).map((l, i) => (
            <li key={l.id}>
              <Chamfer corner={i % 2 ? "tr" : "bl"} cut={26} className="h-full" innerClassName="flex h-full flex-col gap-3 p-5">
                <span className="grid h-12 w-12 place-items-center rounded-[11px] border-2 border-current">{LAYER_ICONS[l.id]}</span>
                <p className="font-display text-lg leading-tight">{l.label}</p>
                <p className="tabular text-4xl font-light">{num(l.count)}</p>
                <p className="mt-auto text-xs text-muted">{l.hint}</p>
              </Chamfer>
            </li>
          ))}
        </ol>
      </section>

      <section className="mt-14 grid gap-8 lg:grid-cols-[1fr_1.2fr]">
        <div>
          <SectionTitle>By anomaly type (24 h)</SectionTitle>
          {o && o.by_pipeline.length ? (
            <EChart label="Alerts by anomaly type" height={240} deps={[o.by_pipeline]}
                    build={(p) => donutChart(o.by_pipeline.map((b) => ({ name: b.meta.label, value: b.n })), p,
                                             String(o.by_pipeline.reduce((s, b) => s + b.n, 0)))} />
          ) : <Empty title="Quiet day">No alerts in the last 24 hours.</Empty>}
        </div>
        <div>
          <SectionTitle>Watching for</SectionTitle>
          <ul className="grid gap-3 sm:grid-cols-2">
            {(pipelines.data ?? []).map((m) => (
              <li key={m.id} className="flex items-start gap-3">
                <PipelineIcon icon={m.icon} label={m.label} />
                <div>
                  <p className="font-semibold">{m.label}
                    {m.edge_enabled === false && <span className="ml-2 text-xs font-normal text-muted">· ready, not enabled at edge</span>}
                  </p>
                  <p className="text-sm text-muted">{m.description}</p>
                </div>
              </li>
            ))}
          </ul>
          <Link href="/about" className="mt-4 inline-flex items-center gap-1 text-sm font-semibold hover:underline">
            How ZaiGuard works <ArrowRight size={14} />
          </Link>
        </div>
      </section>
    </PageBody>
  );
}
