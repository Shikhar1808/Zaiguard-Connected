"use client";

import clsx from "clsx";
import Link from "next/link";

import { useLive } from "@/lib/live";
import { Logo } from "../icons";

const WORD = "zaiguard  surveillance  alert  system  ·  ";

/** Fixed left rail: logo block + giant vertical wordmark, as on the reference site. */
export function Rail() {
  const { status } = useLive();
  return (
    <aside className="fixed inset-y-0 left-0 z-30 hidden w-[var(--rail)] flex-col items-center border-r border-line-soft bg-bg lg:flex"
           aria-label="ZaiGuard">
      <Link href="/" className="mt-9" aria-label="ZaiGuard overview"><Logo size={80} /></Link>
      <div className="relative mt-8 flex-1 overflow-hidden" aria-hidden>
        <div className="rail-word animate font-display text-[86px] leading-none text-ink select-none">
          {WORD.repeat(4)}
        </div>
      </div>
      <div className="mb-6 flex items-center gap-2 text-[11px] uppercase tracking-[0.14em] text-muted" title="Live connection">
        <span className={clsx("h-2 w-2 rounded-full",
          status === "live" ? "bg-ok pulse text-ok" : status === "connecting" ? "bg-med" : "bg-crit")} />
        {status === "live" ? "Live" : status === "connecting" ? "Connecting" : "Offline"}
      </div>
    </aside>
  );
}
