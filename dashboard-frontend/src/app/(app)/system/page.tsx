"use client";

import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { BrainCircuit, Cctv, Database, Radio, Server, ShieldCheck } from "lucide-react";

import { PageBody, PageHeader } from "@/components/shell/Page";
import { Chamfer } from "@/components/ui/Chamfer";
import { ErrorNote, Skeleton } from "@/components/ui/controls";
import { api } from "@/lib/api";
import { dateTime, num, timeAgo } from "@/lib/format";
import { useLive } from "@/lib/live";

function Card({ icon, title, ok, children, testId }: {
  icon: React.ReactNode; title: string; ok: boolean | null; children: React.ReactNode; testId?: string;
}) {
  return (
    <Chamfer corner="br" cut={24} className="h-full" innerClassName="flex h-full flex-col gap-4 p-6" data-testid={testId}>
      <div className="flex items-center justify-between">
        <span className="grid h-12 w-12 place-items-center rounded-[11px] border-2 border-current">{icon}</span>
        <span className={clsx("inline-flex items-center gap-2 text-sm font-semibold",
          ok === null ? "text-muted" : ok ? "text-ok" : "text-crit")}>
          <span className={clsx("h-2.5 w-2.5 rounded-full", ok === null ? "bg-muted" : ok ? "bg-ok" : "bg-crit")} />
          {ok === null ? "Unknown" : ok ? "Healthy" : "Down"}
        </span>
      </div>
      <p className="font-display text-2xl">{title}</p>
      <dl className="space-y-1 text-sm">{children}</dl>
    </Chamfer>
  );
}

const Item = ({ k, v }: { k: string; v: React.ReactNode }) => (
  <div className="flex justify-between gap-4"><dt className="text-muted">{k}</dt><dd className="text-right font-medium">{v}</dd></div>
);

export default function SystemPage() {
  const h = useQuery({ queryKey: ["health"], queryFn: api.health, refetchInterval: 10_000 });
  const { status } = useLive();
  const d = h.data;
  return (
    <PageBody accent="mint">
      <PageHeader eyebrow="System" title="Everything, accounted for."
        lede="Health of every service behind the dashboard. Refreshes every 10 seconds." />
      <ErrorNote error={h.error} />
      {!d ? <div className="grid gap-6 md:grid-cols-3">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-64" />)}</div> : (
        <div className="grid gap-6 md:grid-cols-2 xl:grid-cols-3">
          <Card testId="health-engine" icon={<ShieldCheck />} title="Alert engine" ok={d.engine.ok}>
            <Item k="Response time" v={`${d.engine.latency_ms} ms`} />
            {d.engine.services && Object.entries(d.engine.services).map(([k, v]) => <Item key={k} k={k} v={v ? "reachable" : "unreachable"} />)}
            {!d.engine.ok && <p className="text-crit">{d.engine.detail}</p>}
          </Card>
          <Card testId="health-edge" icon={<Cctv />} title="Edge node" ok={d.prototype.running}>
            <Item k="Cameras reporting" v={num(d.prototype.cameras)} />
            <Item k="Last status" v={d.prototype.status_age_s != null ? `${d.prototype.status_age_s}s ago` : "never"} />
          </Card>
          <Card testId="health-db" icon={<Database />} title="Database" ok={d.database.ok}>
            <Item k="Alerts stored" v={num(d.totals.alerts)} />
            <Item k="Active rules" v={num(d.totals.active_rules)} />
          </Card>
          <Card testId="health-backend" icon={<Server />} title="Dashboard API" ok={d.backend.ok}>
            <Item k="Version" v={d.backend.version} />
            <Item k="Live database feed" v={d.backend.live_listener ? "connected" : "reconnecting"} />
            <Item k="Open dashboards" v={num(d.backend.live_clients)} />
          </Card>
          <Card testId="health-live" icon={<Radio />} title="This browser" ok={status === "live" ? true : status === "offline" ? false : null}>
            <Item k="Live connection" v={status} />
          </Card>
          <Card testId="health-model" icon={<BrainCircuit />} title="Threat model" ok={d.model.present ? true : null}>
            <Item k="Federated model" v={d.model.present ? "in use at the edge" : "not trained yet"} />
            <Item k="Last improved" v={d.model.updated_at ? `${timeAgo(d.model.updated_at)} (${dateTime(d.model.updated_at)})` : "—"} />
          </Card>
        </div>
      )}
    </PageBody>
  );
}
