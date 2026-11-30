"use client";

import { useQuery } from "@tanstack/react-query";
import { ArrowLeft, ImageOff, Keyboard, TrendingUp } from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";

import { AlertRowCompact } from "@/components/alerts/AlertItems";
import { FeedbackActions } from "@/components/alerts/Feedback";
import { SeverityBadge, StatusPill } from "@/components/badges";
import { PipelineIcon } from "@/components/icons";
import { PageBody } from "@/components/shell/Page";
import { Chamfer } from "@/components/ui/Chamfer";
import { Empty, ErrorNote, SectionTitle, Skeleton } from "@/components/ui/controls";
import { api } from "@/lib/api";
import { dateTime, duration, pct, timeAgo } from "@/lib/format";
import type { AlertDetail } from "@/lib/types";

function Evidence({ a }: { a: AlertDetail }) {
  const { snapshot_url, clip_url, clip_type } = a.media;
  if (clip_url) {
    return (
      <video controls preload="metadata" poster={snapshot_url ?? undefined} className="aspect-video w-full bg-black"
             data-testid="evidence-video" aria-label="Evidence clip">
        <source src={clip_url} type={clip_type ?? undefined} />
        Your browser cannot play this clip. <a href={clip_url}>Download it</a>.
      </video>
    );
  }
  if (snapshot_url) {
    // eslint-disable-next-line @next/next/no-img-element
    return <img src={snapshot_url} alt={`Snapshot of ${a.camera_id} at the moment of the alert`} className="aspect-video w-full object-contain bg-black" />;
  }
  return (
    <div className="texture-dark grid aspect-video w-full place-items-center text-[#faf8f4]">
      <div className="text-center"><ImageOff className="mx-auto mb-2 opacity-70" />
        <p className="text-sm opacity-80">No evidence attached — this event did not come with a camera snapshot.</p></div>
    </div>
  );
}

function ThresholdBar({ value, threshold }: { value: number; threshold?: number }) {
  return (
    <div className="relative mt-3 h-3 w-full bg-line-soft" aria-label={`Confidence ${pct(value)}${threshold ? ` against threshold ${pct(threshold)}` : ""}`}>
      <div className="h-full bg-accent-ink" style={{ width: pct(value) }} />
      {threshold != null && (
        <div className="absolute -top-1.5 h-6 w-0.5 bg-crit" style={{ left: pct(Math.min(1, threshold)) }}>
          <span className="absolute left-1.5 top-5 whitespace-nowrap text-[11px] text-crit">threshold {pct(threshold, 1)}</span>
        </div>
      )}
    </div>
  );
}

function Row({ k, v }: { k: string; v: React.ReactNode }) {
  return (
    <div className="flex justify-between gap-6 border-b border-line-soft py-2 text-sm">
      <dt className="text-muted">{k}</dt><dd className="text-right font-medium">{v ?? "—"}</dd>
    </div>
  );
}

export default function AlertDetailPage() {
  const { id } = useParams<{ id: string }>();
  const q = useQuery({ queryKey: ["alert", id], queryFn: () => api.alert(id) });
  const a = q.data;
  const proto = a?.prototype;
  const meta = proto?.meta ?? {};
  const extra = proto?.extra ?? {};

  return (
    <PageBody accent="mint">
      <Link href="/alerts" className="mb-6 inline-flex items-center gap-2 text-sm font-semibold hover:underline">
        <ArrowLeft size={16} /> All alerts
      </Link>
      <ErrorNote error={q.error} />
      {!a ? <Skeleton className="h-[480px]" /> : (
        <>
          <div className="mb-8 flex flex-wrap items-start justify-between gap-6">
            <div className="flex items-start gap-5">
              <PipelineIcon icon={a.pipeline_meta.icon} size={64} label={a.pipeline_meta.label} className="text-accent-ink" />
              <div>
                <div className="flex flex-wrap items-center gap-3"><SeverityBadge tier={a.tier} /><StatusPill status={a.status} /></div>
                <h1 className="mt-2 font-display text-[clamp(2.2rem,4.5vw,3.8rem)] leading-none text-accent-ink">{a.pipeline_meta.label}</h1>
                <p className="lede mt-2 text-lg">{a.camera_id} · {a.zone_label} · {timeAgo(a.timestamp)}</p>
              </div>
            </div>
            <div className="flex flex-col items-end gap-2">
              <FeedbackActions alert={a} shortcuts />
              {a.status === "pending" && <p className="flex items-center gap-1 text-xs text-muted"><Keyboard size={13} /> C confirm · D dismiss</p>}
            </div>
          </div>

          <div className="grid gap-8 xl:grid-cols-[1.5fr_1fr]">
            <div>
              <Chamfer corner="tr" cut={30} innerClassName="p-0 overflow-hidden"><Evidence a={a} /></Chamfer>

              <div className="mt-10" />
              <SectionTitle>Why this alert was raised</SectionTitle>
              <div className="space-y-6">
                <div>
                  <p className="flex justify-between text-sm"><span>Detection confidence</span><span className="tabular font-semibold">{pct(a.raw_confidence, 1)}</span></p>
                  <ThresholdBar value={a.raw_confidence} threshold={a.engine.effective_threshold} />
                  <p className="mt-7 text-sm text-muted">
                    The sensitivity gate compares confidence with a threshold adjusted for the time of day and the zone’s risk.
                    {a.engine.effective_threshold != null && ` It passed by ${pct(a.raw_confidence - a.engine.effective_threshold, 1)}.`}
                  </p>
                </div>
                <dl>
                  <Row k="Assigned severity" v={<SeverityBadge tier={a.tier} />} />
                  <Row k="Escalation of an ongoing incident" v={a.engine.is_escalation ? <span className="inline-flex items-center gap-1 text-high"><TrendingUp size={14} />Yes</span> : "No"} />
                  <Row k="Similarity to dismissed alerts" v={a.suppression_score ? pct(a.suppression_score) : "None found"} />
                  <Row k="Tracked object IDs" v={a.involved_ids?.length ? a.involved_ids.join(", ") : "—"} />
                </dl>
                {(a.suppression_score ?? 0) >= 0.8 && (
                  <p className="border-l-2 border-med bg-accent-soft px-3 py-2 text-sm">
                    This alert is {pct(a.suppression_score)} similar to one an operator dismissed. If it is noise too, dismissing it will teach the engine to suppress it.
                  </p>
                )}
              </div>
            </div>

            <aside className="space-y-8">
              <section>
                <SectionTitle>Details</SectionTitle>
                <dl>
                  <Row k="Time" v={dateTime(a.timestamp)} />
                  <Row k="Camera" v={<Link className="underline-offset-4 hover:underline" href={`/cameras/${a.camera_id}`}>{a.camera_id}</Link>} />
                  <Row k="Zone" v={`${a.zone_label} (${a.zone_id})`} />
                  <Row k="Alert ID" v={<code className="text-xs">{a.alert_id}</code>} />
                  {a.media.prototype_alert_id && <Row k="Edge record" v={<code className="text-xs">{a.media.prototype_alert_id.slice(0, 13)}…</code>} />}
                </dl>
              </section>

              {proto && (
                <section>
                  <SectionTitle>At the edge</SectionTitle>
                  <dl>
                    <Row k="Edge severity" v={String(meta.severity ?? "—")} />
                    <Row k="Detection score" v={meta.detection_score != null ? pct(meta.detection_score) : "—"} />
                    <Row k="Schedule" v={meta.schedule_summary} />
                    <Row k="Track visible for" v={meta.track_duration_s != null ? duration(meta.track_duration_s) : "—"} />
                    <Row k="People / tracks in scene" v={meta.scene ? `${meta.scene.person_count} / ${meta.scene.track_count}` : "—"} />
                    {extra.risk_score != null && <Row k="Dog risk score" v={`${extra.risk_score}/100`} />}
                    {extra.fl_threat_prob != null && <Row k="Federated model threat score" v={pct(extra.fl_threat_prob)} />}
                    {extra.crash_type != null && <Row k="Crash type" v={String(extra.crash_type).replace("_", " ")} />}
                    {meta.threshold_verdict && <Row k="Positive windows" v={`${meta.threshold_verdict.frames_in_violation} / ${meta.threshold_verdict.frames_evaluated}`} />}
                  </dl>
                </section>
              )}

              <section>
                <SectionTitle>Timeline</SectionTitle>
                <ol className="space-y-3 border-l border-line pl-4 text-sm">
                  <li><p className="font-semibold">Detected at the edge</p><p className="text-muted">{dateTime(a.timestamp)}</p></li>
                  {a.engine.received_at && <li><p className="font-semibold">Passed all filtering layers</p><p className="text-muted">{dateTime(a.engine.received_at)}</p></li>}
                  {a.review.map((r) => (
                    <li key={r.at}><p className="font-semibold capitalize">{r.action.replace("alert.", "")}ed by {r.username}</p>
                      <p className="text-muted">{dateTime(r.at)}{(r.details as any)?.permanent ? " · permanent" : ""}</p></li>
                  ))}
                  {!a.review.length && a.action_at && <li><p className="font-semibold capitalize">{a.status}</p><p className="text-muted">{dateTime(a.action_at)}</p></li>}
                </ol>
              </section>
            </aside>
          </div>

          <section className="mt-12">
            <SectionTitle>Earlier on this camera</SectionTitle>
            {a.related.length ? <div className="divide-y divide-line-soft">{a.related.map((r) => <AlertRowCompact key={r.alert_id} a={r} />)}</div>
              : <Empty title="First of its kind">No earlier {a.pipeline_meta.label.toLowerCase()} alerts from {a.camera_id}.</Empty>}
          </section>
        </>
      )}
    </PageBody>
  );
}
