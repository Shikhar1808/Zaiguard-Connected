"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, Lock, Plus, Save, Trash2 } from "lucide-react";
import { useSearchParams } from "next/navigation";
import { Suspense, useEffect, useMemo, useState } from "react";

import { PipelineIcon } from "@/components/icons";
import { PageBody, PageHeader } from "@/components/shell/Page";
import { Chamfer } from "@/components/ui/Chamfer";
import { Button, ErrorNote, Field, Input, Select, SectionTitle, Skeleton } from "@/components/ui/controls";
import { api } from "@/lib/api";
import { dateTime, hourLabel, overlaps, TIERS } from "@/lib/format";
import type { PipelineSettings, SettingsData, Tier } from "@/lib/types";
import { useMe } from "@/lib/useMe";

function Saved({ show }: { show: boolean }) {
  return show ? <span role="status" className="inline-flex items-center gap-1 text-sm font-semibold text-ok"><Check size={15} />Saved · engine reloaded</span> : null;
}

function useSave<T>(fn: (v: T) => Promise<unknown>) {
  const qc = useQueryClient();
  const [done, setDone] = useState(false);
  const m = useMutation({ mutationFn: fn, onSuccess: () => { setDone(true); qc.invalidateQueries({ queryKey: ["settings"] });
    qc.invalidateQueries({ queryKey: ["analytics"] }); setTimeout(() => setDone(false), 4000); },
    onError: () => qc.invalidateQueries({ queryKey: ["settings"] }) });   // show what did get saved
  return { ...m, done };
}

function PipelineCard({ p, editable, preset }: { p: PipelineSettings; editable: boolean; preset?: number }) {
  const [f, setF] = useState({ base: preset ?? p.base_threshold, ttl: p.dedup_ttl_seconds, delta: p.escalation_delta,
                               sim: p.similarity_threshold ?? 0.9 });
  const [tiers, setTiers] = useState(p.tiers.length ? p.tiers : [{ min_confidence: p.base_threshold, tier: "MEDIUM" as Tier }]);
  const save = useSave(async () => {
    // Three requests: if one fails, say which, and what is already live.
    const steps: [string, () => Promise<unknown>][] = [
      ["thresholds", () => api.putThresholds([{ pipeline: p.pipeline, base_threshold: f.base, dedup_ttl_seconds: f.ttl, escalation_delta: f.delta }])],
      ["similarity", () => api.putSimilarity([{ pipeline: p.pipeline, similarity_threshold: f.sim }])],
      ["tiers", () => api.putTiers(p.pipeline, [...tiers].sort((a, b) => b.min_confidence - a.min_confidence))],
    ];
    const saved: string[] = [];
    for (const [name, run] of steps) {
      try { await run(); saved.push(name); } catch (e) {
        throw new Error(`${name} not saved: ${(e as Error).message}` + (saved.length ? ` — already saved and live: ${saved.join(", ")}` : ""));
      }
    }
  });
  const dirty = f.base !== p.base_threshold || f.ttl !== p.dedup_ttl_seconds || f.delta !== p.escalation_delta ||
    f.sim !== (p.similarity_threshold ?? 0.9) || JSON.stringify(tiers) !== JSON.stringify(p.tiers);

  return (
    <Chamfer corner="br" cut={26} className={preset != null ? "ring-2 ring-accent-ink" : ""} innerClassName="p-6"
             data-pipeline={p.pipeline} id={`pipeline-${p.pipeline}`}>
      <div className="mb-5 flex items-center justify-between gap-4">
        <span className="flex items-center gap-3">
          <PipelineIcon icon={p.meta.icon} size={44} label={p.meta.label} />
          <span className="font-display text-2xl">{p.meta.label}</span>
        </span>
        <Saved show={save.done} />
      </div>
      <fieldset disabled={!editable} className="grid gap-5 sm:grid-cols-2">
        <Field label="Base threshold" hint="Minimum confidence before time/zone adjustment" className="sm:col-span-2">
          <div className="flex items-center gap-4">
            <input type="range" min={0.3} max={0.99} step={0.01} value={f.base} aria-label={`Base threshold for ${p.meta.label}`}
                   onChange={(e) => setF({ ...f, base: Number(e.target.value) })} className="flex-1 accent-[var(--accent-ink)]" />
            <span className="tabular w-12 text-right font-display text-xl">{f.base.toFixed(2)}</span>
          </div>
        </Field>
        <Field label="De-duplication window (s)" hint="Repeats within this window are merged">
          <Input type="number" min={5} max={86400} value={f.ttl} onChange={(e) => setF({ ...f, ttl: Number(e.target.value) })} />
        </Field>
        <Field label="Escalation step" hint="Confidence jump that re-alerts an ongoing incident">
          <Input type="number" min={0.01} max={1} step={0.01} value={f.delta} onChange={(e) => setF({ ...f, delta: Number(e.target.value) })} />
        </Field>
        <Field label="Similarity limit" hint="Suppress when this similar to a dismissed alert">
          <Input type="number" min={0.5} max={1} step={0.01} value={f.sim} onChange={(e) => setF({ ...f, sim: Number(e.target.value) })} />
        </Field>
        <div className="sm:col-span-2">
          <p className="mb-2 text-xs font-semibold uppercase tracking-[0.08em] text-muted">Severity tiers (highest first)</p>
          <ul className="space-y-2">
            {tiers.map((t, i) => (
              <li key={i} className="flex items-center gap-3">
                <span className="whitespace-nowrap text-sm text-muted">confidence ≥</span>
                <div className="w-24 shrink-0">
                  <Input type="number" min={0} max={1} step={0.01} value={t.min_confidence} aria-label="Minimum confidence"
                         onChange={(e) => setTiers(tiers.map((x, j) => j === i ? { ...x, min_confidence: Number(e.target.value) } : x))} />
                </div>
                <span className="text-sm text-muted">→</span>
                <Select value={t.tier} aria-label="Tier" onChange={(e) => setTiers(tiers.map((x, j) => j === i ? { ...x, tier: e.target.value as Tier } : x))}>
                  {TIERS.map((x) => <option key={x}>{x}</option>)}
                </Select>
                {editable && tiers.length > 1 && <button type="button" aria-label="Remove tier" onClick={() => setTiers(tiers.filter((_, j) => j !== i))}><Trash2 size={15} /></button>}
              </li>
            ))}
          </ul>
          {editable && tiers.length < 4 && (
            <button type="button" className="mt-2 inline-flex items-center gap-1 text-sm font-semibold"
                    onClick={() => setTiers([...tiers, { min_confidence: 0.5, tier: "LOW" }])}><Plus size={14} />Add tier</button>
          )}
        </div>
      </fieldset>
      {editable && (
        <div className="mt-6 flex flex-wrap items-center gap-3">
          <Button onClick={() => save.mutate(undefined)} disabled={!dirty || save.isPending} icon={<Save size={15} />}>
            {save.isPending ? "Saving…" : "Save & apply"}
          </Button>
          <ErrorNote error={save.error} />
        </div>
      )}
    </Chamfer>
  );
}

function Zones({ data, editable }: { data: SettingsData; editable: boolean }) {
  const [rows, setRows] = useState(data.zones);
  useEffect(() => setRows(data.zones), [data.zones]);
  const save = useSave(() => api.putZones(rows));
  const del = useSave((id: string) => api.deleteZone(id));
  return (
    <section>
      <SectionTitle aside={<Saved show={save.done} />}>Zone risk</SectionTitle>
      <p className="mb-4 text-sm text-muted">Multiplies the threshold: below 1 makes a zone more sensitive (restricted areas), above 1 less (busy public areas).</p>
      <table className="w-full text-left text-sm">
        <thead><tr className="border-b border-line text-xs uppercase tracking-[0.1em] text-muted"><th className="py-2">Zone ID</th><th>Label</th><th>Multiplier</th><th /></tr></thead>
        <tbody>
          {rows.map((z, i) => (
            <tr key={i} className="border-b border-line-soft">
              <td className="py-1.5 pr-3"><Input disabled={!editable || data.zones.some((x) => x.zone_id === z.zone_id)} value={z.zone_id} aria-label="Zone ID"
                    onChange={(e) => setRows(rows.map((r, j) => j === i ? { ...r, zone_id: e.target.value } : r))} /></td>
              <td className="pr-3"><Input disabled={!editable} value={z.zone_label} aria-label="Zone label"
                    onChange={(e) => setRows(rows.map((r, j) => j === i ? { ...r, zone_label: e.target.value } : r))} /></td>
              <td className="pr-3"><Input disabled={!editable} type="number" step={0.05} min={0.1} max={2} value={z.risk_multiplier} className="w-24" aria-label="Risk multiplier"
                    onChange={(e) => setRows(rows.map((r, j) => j === i ? { ...r, risk_multiplier: Number(e.target.value) } : r))} /></td>
              <td>{editable && z.zone_id !== "default" && (
                <button aria-label={`Delete zone ${z.zone_id}`} onClick={() => data.zones.some((x) => x.zone_id === z.zone_id)
                  ? confirm(`Delete zone ${z.zone_id}?`) && del.mutate(z.zone_id) : setRows(rows.filter((_, j) => j !== i))}><Trash2 size={15} /></button>)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {editable && (
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <Button variant="outline" size="sm" icon={<Plus size={14} />} onClick={() => setRows([...rows, { zone_id: "", zone_label: "", risk_multiplier: 1 }])}>Add zone</Button>
          <Button size="sm" icon={<Save size={14} />} disabled={save.isPending || rows.some((r) => !r.zone_id || !r.zone_label)} onClick={() => save.mutate(undefined)}>Save zones</Button>
          <ErrorNote error={save.error || del.error} />
        </div>
      )}
    </section>
  );
}

function TimeOfDay({ data, editable }: { data: SettingsData; editable: boolean }) {
  const [rows, setRows] = useState(data.time_multipliers.map((r) => ({ ...r, label: r.label ?? "" })));
  useEffect(() => setRows(data.time_multipliers.map((r) => ({ ...r, label: r.label ?? "" }))), [data.time_multipliers]);
  const clash = useMemo(() => overlaps(rows), [rows]);
  const save = useSave(() => api.putTimeMultipliers(rows));
  return (
    <section>
      <SectionTitle aside={<Saved show={save.done} />}>Time of day (UTC)</SectionTitle>
      <p className="mb-4 text-sm text-muted">Night hours usually get a multiplier below 1 (more sensitive); busy hours above 1.</p>
      <ul className="space-y-2">
        {rows.map((r, i) => (
          <li key={i} className="flex flex-wrap items-center gap-3 text-sm">
            <Select disabled={!editable} value={r.hour_start} aria-label="From hour" onChange={(e) => setRows(rows.map((x, j) => j === i ? { ...x, hour_start: Number(e.target.value) } : x))}>
              {Array.from({ length: 24 }, (_, h) => <option key={h} value={h}>{hourLabel(h)}</option>)}</Select>
            <span>–</span>
            <Select disabled={!editable} value={r.hour_end} aria-label="To hour" onChange={(e) => setRows(rows.map((x, j) => j === i ? { ...x, hour_end: Number(e.target.value) } : x))}>
              {Array.from({ length: 24 }, (_, h) => <option key={h} value={h}>{hourLabel(h)}</option>)}</Select>
            <span>×</span>
            <Input disabled={!editable} type="number" step={0.05} min={0.1} max={2} value={r.multiplier} className="w-20" aria-label="Multiplier"
                   onChange={(e) => setRows(rows.map((x, j) => j === i ? { ...x, multiplier: Number(e.target.value) } : x))} />
            <Input disabled={!editable} value={r.label} placeholder="label" className="w-40" aria-label="Label"
                   onChange={(e) => setRows(rows.map((x, j) => j === i ? { ...x, label: e.target.value } : x))} />
            {editable && <button aria-label="Remove window" onClick={() => setRows(rows.filter((_, j) => j !== i))}><Trash2 size={15} /></button>}
          </li>
        ))}
      </ul>
      {clash.length > 0 && <p role="alert" className="mt-3 text-sm text-crit">Windows overlap at {clash.map(hourLabel).join(", ")}.</p>}
      {editable && (
        <div className="mt-4 flex flex-wrap items-center gap-3">
          <Button variant="outline" size="sm" icon={<Plus size={14} />} onClick={() => setRows([...rows, { hour_start: 0, hour_end: 0, multiplier: 1, label: "" }])}>Add window</Button>
          <Button size="sm" icon={<Save size={14} />} disabled={save.isPending || clash.length > 0 || rows.some((r) => r.hour_start > r.hour_end)}
                  onClick={() => save.mutate(undefined)}>Save windows</Button>
          <ErrorNote error={save.error} />
        </div>
      )}
    </section>
  );
}

function Users() {
  const qc = useQueryClient();
  const { me } = useMe();
  const users = useQuery({ queryKey: ["users"], queryFn: api.users });
  const [f, setF] = useState({ username: "", display_name: "", password: "", role: "operator" });
  const refresh = () => qc.invalidateQueries({ queryKey: ["users"] });
  const create = useMutation({ mutationFn: () => api.createUser(f), onSuccess: () => { setF({ username: "", display_name: "", password: "", role: "operator" }); refresh(); } });
  const update = useMutation({ mutationFn: ({ id, body }: { id: number; body: any }) => api.updateUser(id, body), onSuccess: refresh });
  const remove = useMutation({ mutationFn: (id: number) => api.deleteUser(id), onSuccess: refresh });
  return (
    <section>
      <SectionTitle>People</SectionTitle>
      {!users.data ? <Skeleton className="h-40" /> : (
        <table className="w-full text-left text-sm" data-testid="users-table">
          <thead><tr className="border-b border-line text-xs uppercase tracking-[0.1em] text-muted">
            <th className="py-2">User</th><th>Role</th><th>Last sign-in</th><th>Status</th><th /></tr></thead>
          <tbody>
            {users.data.map((u) => (
              <tr key={u.id} className="border-b border-line-soft">
                <td className="py-2"><p className="font-medium">{u.display_name || u.username}</p><p className="text-xs text-muted">@{u.username}</p></td>
                <td><Select value={u.role} disabled={u.username === me?.username} aria-label={`Role of ${u.username}`}
                            onChange={(e) => update.mutate({ id: u.id, body: { role: e.target.value } })}>
                  <option value="operator">Operator</option><option value="admin">Admin</option></Select></td>
                <td>{u.last_login_at ? dateTime(u.last_login_at) : "never"}</td>
                <td><button disabled={u.username === me?.username} className="text-sm font-semibold hover:underline disabled:opacity-40"
                            onClick={() => update.mutate({ id: u.id, body: { active: !u.active } })}>{u.active ? "Active" : "Disabled"}</button></td>
                <td className="text-right">{u.username !== me?.username && (
                  <button aria-label={`Delete ${u.username}`} onClick={() => confirm(`Delete ${u.username}?`) && remove.mutate(u.id)}><Trash2 size={15} /></button>)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <form className="mt-6 grid gap-4 sm:grid-cols-2 xl:grid-cols-5" onSubmit={(e) => { e.preventDefault(); create.mutate(); }} aria-label="Add user">
        <Field label="Username"><Input value={f.username} onChange={(e) => setF({ ...f, username: e.target.value })} required minLength={3} /></Field>
        <Field label="Display name"><Input value={f.display_name} onChange={(e) => setF({ ...f, display_name: e.target.value })} /></Field>
        <Field label="Password"><Input type="password" value={f.password} onChange={(e) => setF({ ...f, password: e.target.value })} required minLength={8} autoComplete="new-password" /></Field>
        <Field label="Role"><Select value={f.role} onChange={(e) => setF({ ...f, role: e.target.value })} className="w-full">
          <option value="operator">Operator</option><option value="admin">Admin</option></Select></Field>
        <div className="flex items-end"><Button type="submit" disabled={create.isPending} icon={<Plus size={15} />}>Add user</Button></div>
      </form>
      <div className="mt-2"><ErrorNote error={create.error || update.error || remove.error} /></div>
    </section>
  );
}

function SettingsInner() {
  const { isAdmin } = useMe();
  const sp = useSearchParams();
  const presetPipeline = sp.get("pipeline");
  const presetThreshold = sp.get("threshold") ? Number(sp.get("threshold")) : undefined;
  const q = useQuery({ queryKey: ["settings"], queryFn: api.settings });
  const d = q.data;
  useEffect(() => {
    if (d && presetPipeline) document.getElementById(`pipeline-${presetPipeline}`)?.scrollIntoView({ block: "center" });
  }, [d, presetPipeline]);

  return (
    <PageBody>
      <PageHeader eyebrow="Settings" title="Tune the engine."
        lede={isAdmin ? "Changes apply to the very next event — the alert engine reloads automatically. Every change is logged."
                      : "Read-only: only administrators can change engine settings."}
        actions={!isAdmin && <span className="inline-flex items-center gap-2 text-sm text-muted"><Lock size={15} />Administrator access required</span>} />
      <ErrorNote error={q.error} />
      {!d ? <Skeleton className="h-96" /> : (
        <div className="space-y-16">
          <section>
            <SectionTitle>Per anomaly type</SectionTitle>
            <div className="grid gap-6 xl:grid-cols-2">
              {d.pipelines.map((p) => (
                <PipelineCard key={p.pipeline} p={p} editable={isAdmin}
                              preset={p.pipeline === presetPipeline ? presetThreshold : undefined} />
              ))}
            </div>
          </section>
          <div className="grid gap-12 xl:grid-cols-2">
            <Zones data={d} editable={isAdmin} />
            <TimeOfDay data={d} editable={isAdmin} />
          </div>
          {isAdmin && <Users />}
          <section>
            <SectionTitle>Recent changes</SectionTitle>
            {d.changes.length === 0 ? <p className="text-sm text-muted">No changes yet.</p> : (
              <ol className="space-y-2 text-sm">
                {d.changes.map((c, i) => (
                  <li key={i} className="flex flex-wrap gap-x-3 border-b border-line-soft pb-2">
                    <span className="text-muted">{dateTime(c.at)}</span><strong>{c.username}</strong>
                    <span>{c.action.replace(/^settings\.|^rule\./, "").replace(/_/g, " ")}</span>
                    {c.target && <span className="text-muted">{c.target}</span>}
                  </li>
                ))}
              </ol>
            )}
          </section>
        </div>
      )}
    </PageBody>
  );
}

export default function SettingsPage() {
  return <Suspense><SettingsInner /></Suspense>;
}
