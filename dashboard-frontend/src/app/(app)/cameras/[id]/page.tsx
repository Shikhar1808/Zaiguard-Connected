"use client";

import { useQuery } from "@tanstack/react-query";
import { ArrowLeft, Dog, User } from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";

import { AlertRowCompact } from "@/components/alerts/AlertItems";
import { CameraStatusBadge, LiveFrame, ScheduleBar } from "@/components/cameras/CameraParts";
import { EChart } from "@/components/charts/EChart";
import { PageBody } from "@/components/shell/Page";
import { Chamfer } from "@/components/ui/Chamfer";
import { Empty, ErrorNote, SectionTitle, Skeleton } from "@/components/ui/controls";
import { api } from "@/lib/api";
import { hourlyBars } from "@/lib/charts";
import { hourLabel, isRestrictedAt } from "@/lib/format";

export default function CameraDetailPage() {
  const { id } = useParams<{ id: string }>();
  const q = useQuery({ queryKey: ["camera", id], queryFn: () => api.camera(id), refetchInterval: 10_000 });
  const c = q.data;
  return (
    <PageBody accent="pink">
      <Link href="/cameras" className="mb-6 inline-flex items-center gap-2 text-sm font-semibold hover:underline"><ArrowLeft size={16} /> All cameras</Link>
      <ErrorNote error={q.error} />
      {!c ? <Skeleton className="h-[480px]" /> : (
        <>
          <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
            <div>
              <CameraStatusBadge status={c.status} />
              <h1 className="mt-3 font-display text-[clamp(2.4rem,5vw,4.2rem)] leading-none text-accent-ink">{c.label}</h1>
              <p className="lede mt-2 text-lg">{c.camera_id} · {c.source_kind}{c.resolution[0] ? ` · ${c.resolution[0]}×${c.resolution[1]}` : ""}</p>
            </div>
            <div className="flex gap-6 text-lg">
              <span className="inline-flex items-center gap-2"><User />{c.live.person_count ?? 0} people</span>
              <span className="inline-flex items-center gap-2"><Dog />{c.live.dog_count ?? 0} dogs</span>
            </div>
          </div>
          <div className="grid gap-8 xl:grid-cols-[1.6fr_1fr]">
            <Chamfer corner="tr" cut={30} innerClassName="overflow-hidden"><LiveFrame cam={c} /></Chamfer>
            <div className="space-y-8">
              <section>
                <SectionTitle>Access schedule</SectionTitle>
                <ScheduleBar cam={c} />
                <p className="mt-3 text-sm text-muted">
                  {!c.restricted ? "Unrestricted — no unauthorized-access alerts from this camera."
                    : c.allowed_windows.length ? `Allowed: ${c.allowed_windows.map((w) => `${hourLabel(w.start)}–${hourLabel(w.end)}${w.label ? ` (${w.label})` : ""}`).join(", ")}. Any person outside these hours raises an alert.`
                    : "Always restricted — any person in view raises an alert."}
                </p>
              </section>
              <section>
                <SectionTitle>Alerts by hour (7 days)</SectionTitle>
                <EChart label="Alerts by hour of day" height={180} deps={[c.hourly]}
                        build={(p) => hourlyBars(c.hourly, p, Array.from({ length: 24 }, (_, h) => isRestrictedAt(h, c.allowed_windows, c.restricted)))} />
                <p className="text-xs text-muted">Red hours are restricted.</p>
              </section>
            </div>
          </div>
          <section className="mt-12">
            <SectionTitle>Recent alerts</SectionTitle>
            {c.recent.length ? <div className="divide-y divide-line-soft">{c.recent.map((a) => <AlertRowCompact key={a.alert_id} a={a} />)}</div>
              : <Empty title="All quiet">No alerts from this camera yet.</Empty>}
          </section>
        </>
      )}
    </PageBody>
  );
}
