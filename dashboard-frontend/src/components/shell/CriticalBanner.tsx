"use client";

import { ArrowRight, Siren, X } from "lucide-react";
import Link from "next/link";
import { useEffect } from "react";

import { timeAgo } from "@/lib/format";
import { useLive } from "@/lib/live";
import { Glyph } from "../icons";
import { iconFor } from "./Header";

/** Full-width banner for a new CRITICAL alert (sound is played by LiveProvider). */
export function CriticalBanner() {
  const { critical, dismissCritical } = useLive();

  useEffect(() => {
    if (!critical) return;
    const t = setTimeout(dismissCritical, 30_000);
    return () => clearTimeout(t);
  }, [critical, dismissCritical]);

  if (!critical) return null;
  return (
    <div role="alert" aria-live="assertive" data-testid="critical-banner"
         className="slide-in sticky top-[81px] z-10 mx-4 mt-3 flex items-center gap-4 bg-crit px-5 py-3 text-on-strong cut-br [--cut:16px] sm:mx-8 lg:mx-12">
      <Siren className="flash shrink-0" size={22} />
      <Glyph icon={iconFor(critical.pipeline)} size={22} />
      <p className="min-w-0 flex-1 truncate">
        <strong className="uppercase tracking-[0.12em]">Critical</strong>
        <span className="mx-2 opacity-70">·</span>
        {critical.pipeline.replace(/_/g, " ")} on <strong>{critical.camera_id}</strong>
        <span className="ml-2 opacity-75">{timeAgo(critical.timestamp)}</span>
      </p>
      <Link href={`/alerts/${critical.alert_id}`} onClick={dismissCritical}
            className="inline-flex items-center gap-1 border border-current px-3 py-1 text-sm font-semibold hover:opacity-80">
        Review <ArrowRight size={14} />
      </Link>
      <button onClick={dismissCritical} aria-label="Dismiss banner" className="opacity-80 hover:opacity-100"><X size={18} /></button>
    </div>
  );
}
