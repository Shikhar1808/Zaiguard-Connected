"use client";

import * as Popover from "@radix-ui/react-popover";
import { useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { ArrowRight, Bell, LogOut, Menu, Moon, Sun, Volume2, VolumeX } from "lucide-react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useTheme } from "next-themes";
import { useEffect, useState } from "react";

import { api } from "@/lib/api";
import { timeAgo } from "@/lib/format";
import { useLive } from "@/lib/live";
import { usePrefs } from "@/lib/prefs";
import { playCriticalChime } from "@/lib/sound";
import type { Me } from "@/lib/types";
import { SeverityBadge } from "../badges";
import { Glyph, Logo } from "../icons";
import { IconButton, Toggle } from "../ui/controls";

export const NAV = [
  { href: "/", label: "Overview" },
  { href: "/alerts", label: "Alerts" },
  { href: "/cameras", label: "Cameras" },
  { href: "/analytics", label: "Analytics" },
  { href: "/rules", label: "Rules" },
  { href: "/settings", label: "Settings" },
  { href: "/system", label: "System" },
  { href: "/about", label: "About" },
];

export function isActive(pathname: string, href: string): boolean {
  return href === "/" ? pathname === "/" : pathname === href || pathname.startsWith(`${href}/`);
}

const PANEL = "z-50 w-[300px] border-2 border-ink bg-bg p-5 shadow-none cut-br [--cut:18px] data-[state=open]:slide-in";

function AccessibilityIcon() {
  return (
    <svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" strokeWidth="1.8"
         strokeLinecap="round" aria-hidden>
      <circle cx="12" cy="4.5" r="1.7" fill="currentColor" stroke="none" />
      <path d="M5 8.5c2.3.9 4.6 1.3 7 1.3s4.7-.4 7-1.3M12 9.8v4.4m0 0-3 6.3m3-6.3 3 6.3" />
    </svg>
  );
}

function AccessibilityPanel() {
  const { prefs, set } = usePrefs();
  const all = prefs.reducedMotion && prefs.wideSpacing;
  return (
    <Popover.Root>
      <Popover.Trigger asChild>
        <IconButton label="Accessible display"><AccessibilityIcon /></IconButton>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content align="end" sideOffset={10} className={PANEL}>
          <label className="flex items-center gap-3 font-semibold">
            <Toggle checked={all} onChange={(v) => set({ reducedMotion: v, wideSpacing: v })} label="Accessible display" />
            Accessible display
          </label>
          <ul className="mt-4 space-y-3 text-sm">
            {([
              ["reducedMotion", "Reduced animations"],
              ["wideSpacing", "Adjustable spacing"],
              ["highContrast", "Higher contrast"],
            ] as const).map(([k, label]) => (
              <li key={k} className="flex items-center justify-between gap-3">
                <span className="flex items-center gap-2"><ArrowRight size={13} />{label}</span>
                <Toggle checked={prefs[k]} onChange={(v) => set({ [k]: v })} label={label} />
              </li>
            ))}
            <li className="flex items-center gap-2 text-muted"><ArrowRight size={13} />Compatible with +200% zoom</li>
          </ul>
          <Popover.Arrow className="fill-ink" width={16} height={8} />
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}

function LiveBell() {
  const { feed, unseen, markSeen, status } = useLive();
  const { prefs, set } = usePrefs();
  return (
    <Popover.Root onOpenChange={(o) => o && markSeen()}>
      <span className="relative">
        <Popover.Trigger asChild>
          <IconButton filled label={`Live alerts${unseen ? ` (${unseen} new)` : ""}`}>
            <Bell size={22} />
          </IconButton>
        </Popover.Trigger>
        {/* outside the button so its accessible name is exactly the label */}
        {unseen > 0 && (
          <span data-testid="unseen-count" aria-hidden className="pointer-events-none absolute -right-2 -top-2 grid h-5 min-w-5 place-items-center rounded-full bg-crit px-1 text-[11px] font-bold text-on-strong">
            {unseen > 99 ? "99+" : unseen}
          </span>
        )}
      </span>
      <Popover.Portal>
        <Popover.Content align="end" sideOffset={10} className={clsx(PANEL, "w-[360px]")}>
          <div className="mb-3 flex items-center justify-between">
            <p className="font-semibold">Live alerts</p>
            <button className="flex items-center gap-1 text-xs text-ink-2 hover:text-ink"
                    onClick={() => { set({ sound: !prefs.sound }); if (!prefs.sound) playCriticalChime(0.15); }}
                    aria-pressed={prefs.sound}>
              {prefs.sound ? <Volume2 size={14} /> : <VolumeX size={14} />}
              {prefs.sound ? "Critical sound on" : "Sound muted"}
            </button>
          </div>
          {feed.length === 0 ? (
            <p className="py-6 text-center text-sm text-muted">
              {status === "live" ? "Listening — new alerts appear here instantly." : "Live connection is offline."}
            </p>
          ) : (
            <ul className="max-h-80 divide-y divide-line-soft overflow-auto scrollbar-thin">
              {feed.map((a) => (
                <li key={a.alert_id}>
                  <Popover.Close asChild>
                    <Link href={`/alerts/${a.alert_id}`} className="flex items-center gap-3 py-2.5 hover:bg-surface-2">
                      <Glyph icon={iconFor(a.pipeline)} size={20} />
                      <span className="min-w-0 flex-1">
                        <span className="block truncate text-sm">{a.camera_id}</span>
                        <span className="text-xs text-muted">{timeAgo(a.timestamp)}</span>
                      </span>
                      <SeverityBadge tier={a.tier} compact />
                    </Link>
                  </Popover.Close>
                </li>
              ))}
            </ul>
          )}
          <Link href="/alerts" className="mt-3 inline-flex items-center gap-1 text-sm font-semibold">
            All alerts <ArrowRight size={14} />
          </Link>
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}

export function iconFor(pipeline: string): string {
  return { unauth_access: "unauth", dog_attack: "dog", violence: "violence", accident: "accident" }[pipeline] ?? "generic";
}

function ThemeToggle() {
  const { resolvedTheme, setTheme } = useTheme();
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);
  const dark = mounted && resolvedTheme === "dark";
  return (
    <IconButton label={dark ? "Switch to light mode" : "Switch to dark mode"} onClick={() => setTheme(dark ? "light" : "dark")}
                data-testid="theme-toggle">
      {dark ? <Sun size={22} /> : <Moon size={22} />}
    </IconButton>
  );
}

function UserMenu({ me }: { me?: Me }) {
  const router = useRouter();
  const qc = useQueryClient();
  const logout = async () => {
    await api.logout().catch(() => {});
    qc.clear();
    router.replace("/login");
  };
  const initials = (me?.display_name || me?.username || "?").split(/\s+/).map((s) => s[0]).join("").slice(0, 2).toUpperCase();
  return (
    <Popover.Root>
      <Popover.Trigger asChild>
        <IconButton label={`Account: ${me?.username ?? ""}`} className="font-display text-base">{initials}</IconButton>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content align="end" sideOffset={10} className={PANEL}>
          <p className="font-display text-xl">{me?.display_name || me?.username}</p>
          <p className="text-sm text-muted">@{me?.username} · <span className="uppercase tracking-wider">{me?.role}</span></p>
          <button onClick={logout} className="mt-4 flex items-center gap-2 text-sm font-semibold hover:underline">
            <LogOut size={15} /> Sign out
          </button>
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}

export function Header({ me }: { me?: Me }) {
  const pathname = usePathname();
  const [open, setOpen] = useState(false);
  return (
    <header className="sticky top-0 z-20 border-b border-line-soft bg-[color-mix(in_srgb,var(--bg)_88%,transparent)] backdrop-blur">
      <div className="flex items-center gap-4 px-4 py-4 sm:px-8 lg:px-12">
        <Link href="/" className="lg:hidden" aria-label="ZaiGuard overview"><Logo size={46} /></Link>
        <button className="lg:hidden" aria-label="Menu" aria-expanded={open} onClick={() => setOpen(!open)}><Menu /></button>
        <nav aria-label="Main" className={clsx("flex-1", open ? "block" : "hidden lg:block")}>
          <ul className="flex flex-col gap-3 lg:flex-row lg:flex-wrap lg:gap-x-7 lg:gap-y-2">
            {NAV.map((n) => (
              <li key={n.href}>
                <Link href={n.href} onClick={() => setOpen(false)} aria-current={isActive(pathname, n.href) ? "page" : undefined}
                      className="nav-link text-[19px] font-light">
                  {n.label}
                </Link>
              </li>
            ))}
          </ul>
        </nav>
        <div className="ml-auto flex items-center gap-3">
          <AccessibilityPanel />
          <ThemeToggle />
          <LiveBell />
          <UserMenu me={me} />
        </div>
      </div>
    </header>
  );
}
