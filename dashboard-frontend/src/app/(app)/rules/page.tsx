"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Plus, Timer, Trash2 } from "lucide-react";
import { useState } from "react";

import { PipelineTag } from "@/components/badges";
import { PageBody, PageHeader } from "@/components/shell/Page";
import { Chamfer } from "@/components/ui/Chamfer";
import { Button, Empty, ErrorNote, Field, Input, Select, SectionTitle, Skeleton, Toggle } from "@/components/ui/controls";
import { api } from "@/lib/api";
import { DAYS, dateTime, daysFromMask, hourLabel, timeAgo } from "@/lib/format";
import { useMe } from "@/lib/useMe";

const EXPIRY = [["1", "1 hour"], ["24", "24 hours"], ["168", "7 days"], ["720", "30 days"], ["", "Never (permanent)"]];

function NewRule({ onDone }: { onDone: () => void }) {
  const pipelines = useQuery({ queryKey: ["pipelines"], queryFn: api.pipelines, staleTime: 300_000 });
  const cameras = useQuery({ queryKey: ["cameras"], queryFn: api.cameras });
  const [f, setF] = useState({ camera_id: "", pipeline: "", zone_id: "", hours: false, hour_start: 0, hour_end: 6,
                               days: [] as number[], expires: "24" });
  const m = useMutation({
    mutationFn: () => api.createRule({
      camera_id: f.camera_id.trim(), pipeline: f.pipeline, zone_id: f.zone_id.trim() || null,
      hour_start: f.hours ? f.hour_start : null, hour_end: f.hours ? f.hour_end : null,
      days_mask: f.days.length ? f.days.reduce((m, d) => m | (1 << d), 0) : null,
      expires_in_hours: f.expires ? Number(f.expires) : null,
    }),
    onSuccess: onDone,
  });
  return (
    <Chamfer corner="br" cut={24} innerClassName="p-6">
      <form onSubmit={(e) => { e.preventDefault(); m.mutate(); }} className="grid gap-5 md:grid-cols-2 xl:grid-cols-4" aria-label="New suppression rule">
        <Field label="Camera">
          <Input list="camera-list" value={f.camera_id} onChange={(e) => setF({ ...f, camera_id: e.target.value })} required placeholder="cam_01" />
          <datalist id="camera-list">{cameras.data?.cameras.map((c) => <option key={c.camera_id} value={c.camera_id}>{c.label}</option>)}</datalist>
        </Field>
        <Field label="Anomaly type">
          <Select value={f.pipeline} onChange={(e) => setF({ ...f, pipeline: e.target.value })} required className="w-full">
            <option value="">Choose…</option>
            {pipelines.data?.map((p) => <option key={p.id} value={p.id}>{p.label}</option>)}
          </Select>
        </Field>
        <Field label="Zone (optional)"><Input value={f.zone_id} onChange={(e) => setF({ ...f, zone_id: e.target.value })} placeholder="any zone" /></Field>
        <Field label="Expires">
          <Select value={f.expires} onChange={(e) => setF({ ...f, expires: e.target.value })} className="w-full">
            {EXPIRY.map(([v, l]) => <option key={l} value={v}>{l}</option>)}
          </Select>
        </Field>
        <div className="md:col-span-2">
          <label className="flex items-center gap-3 text-sm font-semibold">
            <Toggle checked={f.hours} onChange={(v) => setF({ ...f, hours: v })} label="Only during certain hours" /> Only during certain hours (UTC)
          </label>
          {f.hours && (
            <div className="mt-3 flex items-center gap-3">
              <Select value={f.hour_start} onChange={(e) => setF({ ...f, hour_start: Number(e.target.value) })} aria-label="From hour">
                {Array.from({ length: 24 }, (_, h) => <option key={h} value={h}>{hourLabel(h)}</option>)}</Select>
              <span>to</span>
              <Select value={f.hour_end} onChange={(e) => setF({ ...f, hour_end: Number(e.target.value) })} aria-label="To hour">
                {Array.from({ length: 24 }, (_, h) => <option key={h} value={h}>{hourLabel(h)}</option>)}</Select>
            </div>
          )}
        </div>
        <fieldset className="md:col-span-2">
          <legend className="mb-2 text-xs font-semibold uppercase tracking-[0.08em] text-muted">Days (none = every day)</legend>
          <div className="flex flex-wrap gap-2">
            {DAYS.map((d, i) => (
              <button type="button" key={d} aria-pressed={f.days.includes(i)}
                      onClick={() => setF({ ...f, days: f.days.includes(i) ? f.days.filter((x) => x !== i) : [...f.days, i] })}
                      className={`h-9 w-12 border-2 border-ink text-sm font-semibold ${f.days.includes(i) ? "bg-ink text-bg" : ""}`}>{d}</button>
            ))}
          </div>
        </fieldset>
        <div className="flex items-end gap-3 md:col-span-2 xl:col-span-4">
          <Button type="submit" disabled={m.isPending || !f.camera_id || !f.pipeline} icon={<Plus size={16} />}>Create rule</Button>
          <ErrorNote error={m.error} />
        </div>
      </form>
    </Chamfer>
  );
}

export default function RulesPage() {
  const { isAdmin } = useMe();
  const qc = useQueryClient();
  const [expired, setExpired] = useState(false);
  const [adding, setAdding] = useState(false);
  const rules = useQuery({ queryKey: ["rules", expired], queryFn: () => api.rules(expired) });
  const refresh = () => qc.invalidateQueries({ queryKey: ["rules"] });
  const expire = useMutation({ mutationFn: api.expireRule, onSuccess: refresh });
  const del = useMutation({ mutationFn: api.deleteRule, onSuccess: refresh });

  return (
    <PageBody>
      <PageHeader eyebrow="Rules" title="Quiet, on purpose."
        lede="Suppression rules silence known, harmless activity. Dismissing an alert creates one automatically; admins can add their own."
        actions={isAdmin && <Button onClick={() => setAdding(!adding)} icon={<Plus size={16} />}>{adding ? "Close" : "New rule"}</Button>} />
      {adding && <div className="mb-10"><NewRule onDone={() => { setAdding(false); refresh(); }} /></div>}
      <SectionTitle aside={<label className="flex items-center gap-2 text-sm"><Toggle checked={expired} onChange={setExpired} label="Show expired" />Show expired</label>}>
        {expired ? "All rules" : "Active rules"}
      </SectionTitle>
      <ErrorNote error={rules.error || expire.error || del.error} />
      {!rules.data ? <Skeleton className="h-64" /> : rules.data.length === 0 ? (
        <Empty title="No rules">Nothing is being suppressed by rules right now.</Empty>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full min-w-[820px] text-left text-sm" data-testid="rules-table">
            <thead><tr className="border-b border-line text-xs uppercase tracking-[0.1em] text-muted">
              <th className="py-3">Type</th><th className="py-3">Camera · zone</th><th className="py-3">When</th>
              <th className="py-3">Source</th><th className="py-3">Expires</th><th className="py-3" /></tr></thead>
            <tbody>
              {rules.data.map((r) => (
                <tr key={r.id} className={`border-b border-line-soft ${r.active ? "" : "text-muted"}`} data-rule-id={r.id}>
                  <td className="py-3"><PipelineTag meta={r.pipeline_meta} /></td>
                  <td className="py-3">{r.camera_id}<span className="text-muted"> · {r.zone_id ?? "any zone"}</span></td>
                  <td className="py-3">{r.hour_start != null ? `${hourLabel(r.hour_start)}–${hourLabel(r.hour_end ?? 23)}` : "All day"} · {daysFromMask(r.days_mask)}</td>
                  <td className="py-3">{r.source === "auto_promoted" ? "Auto-promoted" : "Manual / dismissal"}<p className="text-xs text-muted">{timeAgo(r.created_at)}</p></td>
                  <td className="py-3">{r.expires_at ? (r.active ? dateTime(r.expires_at) : `Expired ${timeAgo(r.expires_at)}`) : "Never"}</td>
                  <td className="py-3 text-right">
                    {isAdmin && (
                      <span className="inline-flex gap-2">
                        {r.active && <Button size="sm" variant="outline" icon={<Timer size={14} />} onClick={() => expire.mutate(r.id)}>Expire now</Button>}
                        <Button size="sm" variant="ghost" icon={<Trash2 size={14} />} aria-label="Delete rule"
                                onClick={() => confirm("Delete this rule permanently?") && del.mutate(r.id)}>Delete</Button>
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </PageBody>
  );
}
