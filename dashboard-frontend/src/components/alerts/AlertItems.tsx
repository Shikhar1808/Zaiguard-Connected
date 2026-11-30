"use client";

import clsx from "clsx";
import { ArrowUpRight } from "lucide-react";
import Link from "next/link";

import { pct, timeAgo } from "@/lib/format";
import type { Alert } from "@/lib/types";
import { SeverityBadge, StatusPill } from "../badges";
import { PipelineIcon } from "../icons";
import { Chamfer } from "../ui/Chamfer";

export function AlertRowCompact({ a }: { a: Alert }) {
  return (
    <Link href={`/alerts/${a.alert_id}`} data-alert-id={a.alert_id}
          className="group flex items-center gap-4 py-3 transition-colors hover:bg-surface-2">
      <PipelineIcon icon={a.pipeline_meta.icon} size={38} label={a.pipeline_meta.label} />
      <div className="min-w-0 flex-1">
        <p className="truncate font-medium">{a.pipeline_meta.label} <span className="text-muted">· {a.camera_id}</span></p>
        <p className="text-xs text-muted">{timeAgo(a.timestamp)} · confidence {pct(a.effective_conf)}</p>
      </div>
      <div className="flex flex-col items-end gap-1">
        <SeverityBadge tier={a.tier} />
        <StatusPill status={a.status} />
      </div>
      <ArrowUpRight size={16} className="text-muted opacity-0 transition-opacity group-hover:opacity-100" />
    </Link>
  );
}

export function Kpi({ label, value, sub, tone, testId }: {
  label: string; value: React.ReactNode; sub?: React.ReactNode; tone?: "crit" | "ok" | "muted"; testId?: string;
}) {
  return (
    <Chamfer corner="br" cut={20} className="h-full" innerClassName="p-5" data-testid={testId}>
      <p className="text-xs font-semibold uppercase tracking-[0.12em] text-muted">{label}</p>
      <p className={clsx("tabular mt-2 text-[clamp(2.3rem,4vw,3.4rem)] font-light leading-none",
        tone === "crit" && "text-crit", tone === "ok" && "text-ok", tone === "muted" && "text-muted")}>{value}</p>
      {sub && <p className="mt-2 text-sm text-muted">{sub}</p>}
    </Chamfer>
  );
}
