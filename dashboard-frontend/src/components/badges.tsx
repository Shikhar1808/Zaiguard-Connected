import clsx from "clsx";
import { Check, CircleDashed, X } from "lucide-react";

import { TIER_LABEL } from "@/lib/format";
import type { PipelineMeta, ReviewStatus, Tier } from "@/lib/types";
import { Glyph } from "./icons";

const TIER_STYLE: Record<Tier, string> = {
  CRITICAL: "text-crit bg-[color-mix(in_srgb,var(--crit)_13%,transparent)] shadow-[inset_0_0_0_1px_var(--crit)]",
  HIGH: "text-high bg-[color-mix(in_srgb,var(--high)_13%,transparent)] shadow-[inset_0_0_0_1px_var(--high)]",
  MEDIUM: "text-med bg-[color-mix(in_srgb,var(--med)_13%,transparent)] shadow-[inset_0_0_0_1px_var(--med)]",
  LOW: "text-low bg-[color-mix(in_srgb,var(--low)_13%,transparent)] shadow-[inset_0_0_0_1px_var(--low)]",
};

const TIER_MARK: Record<Tier, string> = { CRITICAL: "■■■■", HIGH: "■■■□", MEDIUM: "■■□□", LOW: "■□□□" };

export function SeverityBadge({ tier, compact = false }: { tier: Tier; compact?: boolean }) {
  return (
    <span data-tier={tier} className={clsx(
      "cut-tr inline-flex items-center gap-1.5 px-2 py-0.5 text-[11px] font-bold uppercase tracking-[0.1em] [--cut:7px]",
      TIER_STYLE[tier])}>
      <span aria-hidden className="text-[7px] tracking-[0.05em]">{TIER_MARK[tier]}</span>
      {compact ? tier[0] : TIER_LABEL[tier]}
    </span>
  );
}

export function StatusPill({ status }: { status: ReviewStatus }) {
  const map = {
    pending: { icon: <CircleDashed size={13} />, text: "Pending", cls: "text-ink-2" },
    confirmed: { icon: <Check size={13} />, text: "Confirmed", cls: "text-ok" },
    dismissed: { icon: <X size={13} />, text: "Dismissed", cls: "text-muted line-through decoration-1" },
  }[status];
  return (
    <span className={clsx("inline-flex items-center gap-1 text-xs font-semibold", map.cls)} data-status={status}>
      {map.icon}{map.text}
    </span>
  );
}

export function PipelineTag({ meta, showLabel = true }: { meta: PipelineMeta; showLabel?: boolean }) {
  return (
    <span className="inline-flex items-center gap-2 text-sm" title={meta.description || meta.label}>
      <span className="grid h-7 w-7 place-items-center rounded-[7px] border-[1.5px] border-current">
        <Glyph icon={meta.icon} size={16} />
      </span>
      {showLabel && <span>{meta.label}</span>}
    </span>
  );
}
