"use client";

import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { ChevronLeft, ChevronRight, Download, Search, Video } from "lucide-react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useState } from "react";

import { FeedbackActions } from "@/components/alerts/Feedback";
import { SeverityBadge, StatusPill } from "@/components/badges";
import { PipelineIcon } from "@/components/icons";
import { PageBody, PageHeader } from "@/components/shell/Page";
import { Button, Empty, ErrorNote, Field, Input, Select, Skeleton } from "@/components/ui/controls";
import { api, type AlertQuery } from "@/lib/api";
import { dateTime, num, pct, timeAgo, TIERS, TIER_LABEL } from "@/lib/format";

const RANGES = [["1h", "Last hour"], ["24h", "Last 24 hours"], ["7d", "Last 7 days"], ["30d", "Last 30 days"], ["90d", "Last 90 days"]];

function AlertsInner() {
  const router = useRouter();
  const pathname = usePathname();
  const sp = useSearchParams();
  const filters: AlertQuery = {
    range: sp.get("range") || "7d", pipeline: sp.get("pipeline") || "", tier: sp.get("tier") || "",
    status: sp.get("status") || "", q: sp.get("q") || "", sort: sp.get("sort") || "newest",
    page: Number(sp.get("page") || 1), size: 25,
  };
  const [search, setSearch] = useState(filters.q ?? "");
  useEffect(() => setSearch(filters.q ?? ""), [filters.q]);

  const set = (patch: Partial<AlertQuery>) => {
    const next = new URLSearchParams(sp.toString());
    Object.entries({ ...patch, page: patch.page ?? 1 }).forEach(([k, v]) =>
      v === "" || v === undefined || v === null || (k === "page" && v === 1) ? next.delete(k) : next.set(k, String(v)));
    router.replace(`${pathname}?${next.toString()}`, { scroll: false });
  };

  const pipelines = useQuery({ queryKey: ["pipelines"], queryFn: api.pipelines, staleTime: 300_000 });
  const q = useQuery({ queryKey: ["alerts", filters], queryFn: () => api.alerts(filters), placeholderData: keepPreviousData });
  const data = q.data;

  return (
    <PageBody accent="mint">
      <PageHeader eyebrow="Alerts" title="Every alert, one place."
        lede={data ? `${num(data.total)} alert${data.total === 1 ? "" : "s"} match these filters.` : "Filter, inspect and review."}
        actions={<a href={api.exportUrl({ ...filters, page: undefined, size: undefined })} download>
          <Button variant="outline" icon={<Download size={16} />}>Export CSV</Button></a>} />

      <form role="search" onSubmit={(e) => { e.preventDefault(); set({ q: search }); }}
            className="mb-6 grid gap-4 border-y border-line-soft py-5 sm:grid-cols-2 lg:grid-cols-6">
        <Field label="Search" className="lg:col-span-2">
          <div className="relative">
            <Search size={16} className="absolute left-1 top-3 text-muted" />
            <Input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Camera, zone or alert ID" className="pl-7" aria-label="Search alerts" />
          </div>
        </Field>
        <Field label="Time range">
          <Select value={filters.range} onChange={(e) => set({ range: e.target.value })} className="w-full" aria-label="Time range">
            {RANGES.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
          </Select>
        </Field>
        <Field label="Anomaly type">
          <Select value={filters.pipeline} onChange={(e) => set({ pipeline: e.target.value })} className="w-full" aria-label="Anomaly type">
            <option value="">All types</option>
            {pipelines.data?.map((p) => <option key={p.id} value={p.id}>{p.label}</option>)}
          </Select>
        </Field>
        <Field label="Severity">
          <Select value={filters.tier} onChange={(e) => set({ tier: e.target.value })} className="w-full" aria-label="Severity">
            <option value="">All severities</option>
            {TIERS.map((t) => <option key={t} value={t}>{TIER_LABEL[t]}</option>)}
            <option value="CRITICAL,HIGH">Critical + High</option>
          </Select>
        </Field>
        <Field label="Review status">
          <Select value={filters.status} onChange={(e) => set({ status: e.target.value })} className="w-full" aria-label="Review status">
            <option value="">Any status</option>
            <option value="pending">Pending</option>
            <option value="confirmed">Confirmed</option>
            <option value="dismissed">Dismissed</option>
          </Select>
        </Field>
      </form>

      <ErrorNote error={q.error} />
      <div className="mb-3 flex items-center justify-between text-sm">
        <span className="text-muted">Sort by</span>
        <Select value={filters.sort} onChange={(e) => set({ sort: e.target.value })} aria-label="Sort">
          <option value="newest">Newest first</option>
          <option value="oldest">Oldest first</option>
          <option value="tier">Severity</option>
          <option value="confidence">Confidence</option>
        </Select>
      </div>

      {!data ? <Skeleton className="h-96" /> : data.items.length === 0 ? (
        <Empty title="No alerts match">Try a wider time range or clear a filter.</Empty>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full min-w-[860px] border-collapse text-left" data-testid="alerts-table">
            <thead>
              <tr className="border-b border-line text-xs uppercase tracking-[0.1em] text-muted">
                <th className="py-3 pr-4 font-semibold">Type</th>
                <th className="py-3 pr-4 font-semibold">Severity</th>
                <th className="py-3 pr-4 font-semibold">Camera · zone</th>
                <th className="py-3 pr-4 font-semibold">Confidence</th>
                <th className="py-3 pr-4 font-semibold">When</th>
                <th className="py-3 pr-4 font-semibold">Status</th>
                <th className="py-3 font-semibold"><span className="sr-only">Actions</span></th>
              </tr>
            </thead>
            <tbody>
              {data.items.map((a) => (
                <tr key={a.alert_id} data-alert-id={a.alert_id} tabIndex={0}
                    onClick={() => router.push(`/alerts/${a.alert_id}`)}
                    onKeyDown={(e) => e.key === "Enter" && router.push(`/alerts/${a.alert_id}`)}
                    className="cursor-pointer border-b border-line-soft transition-colors hover:bg-accent-soft focus:bg-accent-soft">
                  <td className="py-3 pr-4">
                    <span className="flex items-center gap-3">
                      <PipelineIcon icon={a.pipeline_meta.icon} size={36} label={a.pipeline_meta.label} />
                      <span className="font-medium">{a.pipeline_meta.label}</span>
                      {a.media.clip_url && <Video size={14} className="text-muted" aria-label="Has video" />}
                    </span>
                  </td>
                  <td className="py-3 pr-4"><SeverityBadge tier={a.tier} /></td>
                  <td className="py-3 pr-4"><p>{a.camera_id}</p><p className="text-xs text-muted">{a.zone_label}</p></td>
                  <td className="py-3 pr-4">
                    <div className="flex items-center gap-2">
                      <span className="h-1.5 w-20 bg-line-soft" aria-hidden>
                        <span className="block h-full bg-accent-ink" style={{ width: pct(a.effective_conf) }} />
                      </span>
                      <span className="tabular text-sm">{pct(a.effective_conf)}</span>
                    </div>
                  </td>
                  <td className="py-3 pr-4 text-sm"><p>{timeAgo(a.timestamp)}</p><p className="text-xs text-muted">{dateTime(a.timestamp)}</p></td>
                  <td className="py-3 pr-4"><StatusPill status={a.status} /></td>
                  <td className="py-3 text-right"><FeedbackActions alert={a} size="sm" /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {data && data.pages > 1 && (
        <nav aria-label="Pagination" className="mt-6 flex items-center justify-end gap-3 text-sm">
          <Button size="sm" variant="outline" disabled={data.page <= 1} onClick={() => set({ page: data.page - 1 })}
                  icon={<ChevronLeft size={15} />}>Previous</Button>
          <span className="tabular">Page {data.page} of {data.pages}</span>
          <Button size="sm" variant="outline" disabled={data.page >= data.pages} onClick={() => set({ page: data.page + 1 })}>
            Next <ChevronRight size={15} /></Button>
        </nav>
      )}
    </PageBody>
  );
}

export default function AlertsPage() {
  return <Suspense><AlertsInner /></Suspense>;
}
