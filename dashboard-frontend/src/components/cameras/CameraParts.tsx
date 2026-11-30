"use client";

import clsx from "clsx";
import { CameraOff, Dog, Lock, LockOpen, User } from "lucide-react";
import Link from "next/link";
import { useEffect, useState } from "react";

import { hourLabel, isRestrictedAt, timeAgo } from "@/lib/format";
import type { Camera } from "@/lib/types";
import { Chamfer } from "../ui/Chamfer";

const STATUS: Record<string, { label: string; cls: string }> = {
  connected: { label: "Live", cls: "bg-ok text-on-strong" },
  stalled: { label: "Stalled", cls: "bg-med text-on-strong" },
  connecting: { label: "Connecting", cls: "bg-med text-on-strong" },
  failed: { label: "No input", cls: "bg-crit text-on-strong" },
  offline: { label: "Offline", cls: "bg-ink-2 text-bg" },
  disabled: { label: "Disabled", cls: "bg-line-soft text-ink-2" },
};

export function CameraStatusBadge({ status }: { status: string }) {
  const s = STATUS[status] ?? { label: status, cls: "bg-line-soft text-ink" };
  return <span data-status={status} className={clsx("px-2 py-0.5 text-[11px] font-bold uppercase tracking-[0.12em]", s.cls)}>{s.label}</span>;
}

/** Latest annotated frame, refreshed ~1 fps; NO INPUT placeholder otherwise. */
export function LiveFrame({ cam, interval = 1000, className }: { cam: Camera; interval?: number; className?: string }) {
  const [tick, setTick] = useState(0);
  const [broken, setBroken] = useState(false);
  useEffect(() => {
    if (!cam.frame_url) return;
    const t = setInterval(() => setTick((n) => n + 1), interval);
    return () => clearInterval(t);
  }, [cam.frame_url, interval]);
  useEffect(() => setBroken(false), [cam.frame_url]);
  // A failed frame (camera reconnecting, file being replaced) is retried every
  // few seconds instead of leaving the tile on NO INPUT for good.
  useEffect(() => {
    if (broken && tick % 3 === 0) setBroken(false);
  }, [tick, broken]);

  if (!cam.frame_url || broken) {
    return (
      <div className={clsx("texture-dark grid aspect-video place-items-center text-[#faf8f4]", className)}>
        <div className="text-center">
          <CameraOff className="mx-auto mb-2 opacity-80" />
          <p className="font-display text-xl tracking-[0.1em]">NO INPUT</p>
          <p className="text-xs opacity-70">{cam.status === "offline" ? "Edge node not running" : "Waiting for frames"}</p>
        </div>
      </div>
    );
  }
  return (
    // eslint-disable-next-line @next/next/no-img-element
    <img src={`${cam.frame_url}?t=${tick}`} alt={`Live view of ${cam.label}`} onError={() => setBroken(true)}
         className={clsx("aspect-video w-full bg-black object-cover", className)} />
  );
}

export function ScheduleBar({ cam, now = new Date() }: { cam: Pick<Camera, "allowed_windows" | "restricted">; now?: Date }) {
  const hour = now.getHours();
  return (
    <div>
      <div className="flex h-3 gap-px" aria-label="24-hour access schedule" role="img">
        {Array.from({ length: 24 }, (_, h) => {
          const restricted = isRestrictedAt(h, cam.allowed_windows, cam.restricted);
          return <span key={h} title={`${hourLabel(h)} — ${restricted ? "restricted" : "allowed"}`}
                       className={clsx("flex-1", restricted ? "bg-crit/75" : "bg-line-soft",
                                       h === hour && "outline outline-2 outline-ink")} />;
        })}
      </div>
      <div className="mt-1 flex justify-between text-[10px] text-muted"><span>00</span><span>06</span><span>12</span><span>18</span><span>24</span></div>
    </div>
  );
}

export function CameraTile({ cam }: { cam: Camera }) {
  return (
    <Chamfer corner="br" cut={28} className="h-full" innerClassName="flex h-full flex-col" data-camera={cam.camera_id}>
      <Link href={`/cameras/${cam.camera_id}`} className="group block">
        <div className="relative overflow-hidden">
          <LiveFrame cam={cam} />
          <div className="absolute left-3 top-3 flex gap-2"><CameraStatusBadge status={cam.status} /></div>
          {cam.restricted_now && (
            <span className="absolute right-3 top-3 inline-flex items-center gap-1 bg-crit px-2 py-0.5 text-[11px] font-bold uppercase tracking-[0.1em] text-on-strong">
              <Lock size={11} /> Restricted now
            </span>
          )}
        </div>
      </Link>
      <div className="flex flex-1 flex-col gap-3 p-5">
        <div className="flex items-start justify-between gap-3">
          <div>
            <Link href={`/cameras/${cam.camera_id}`} className="font-display text-2xl hover:underline">{cam.label}</Link>
            <p className="text-xs text-muted">{cam.camera_id} · {cam.source_kind}{cam.live.fps ? ` · ${cam.live.fps} fps` : ""}</p>
          </div>
          <div className="flex gap-3 text-sm" aria-label="Currently in view">
            <span className="inline-flex items-center gap-1" title="People"><User size={15} />{cam.live.person_count ?? 0}</span>
            <span className="inline-flex items-center gap-1" title="Dogs"><Dog size={15} />{cam.live.dog_count ?? 0}</span>
          </div>
        </div>
        <ScheduleBar cam={cam} />
        <div className="mt-auto flex items-center justify-between text-sm">
          <span className="inline-flex items-center gap-1 text-muted">
            {cam.restricted ? <Lock size={13} /> : <LockOpen size={13} />}
            {cam.restricted ? (cam.allowed_windows.length ? "Scheduled access" : "Always restricted") : "Unrestricted"}
          </span>
          <span><strong className="tabular">{cam.alerts_24h ?? 0}</strong> alerts / 24 h
            {cam.last_alert_at && <span className="text-muted"> · last {timeAgo(cam.last_alert_at)}</span>}</span>
        </div>
      </div>
    </Chamfer>
  );
}
