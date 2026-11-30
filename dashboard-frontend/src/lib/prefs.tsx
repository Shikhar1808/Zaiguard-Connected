"use client";

/**
 * Per-viewer preferences: the "Accessible display" panel (as on the reference
 * site) plus sound. Stored in localStorage, applied as data-* attributes on
 * <html> that globals.css reacts to.
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";

export interface Prefs {
  reducedMotion: boolean;
  wideSpacing: boolean;
  highContrast: boolean;
  sound: boolean;
}

const DEFAULTS: Prefs = { reducedMotion: false, wideSpacing: false, highContrast: false, sound: true };
const KEY = "zaiguard.prefs";

const Ctx = createContext<{ prefs: Prefs; set: (p: Partial<Prefs>) => void }>({ prefs: DEFAULTS, set: () => {} });

export function readPrefs(): Prefs {
  try {
    return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(KEY) || "{}") };
  } catch {
    return DEFAULTS;
  }
}

export function applyPrefs(p: Prefs, root: HTMLElement = document.documentElement): void {
  root.dataset.motion = p.reducedMotion ? "reduced" : "full";
  root.dataset.spacing = p.wideSpacing ? "wide" : "normal";
  root.dataset.contrast = p.highContrast ? "high" : "normal";
}

export function PrefsProvider({ children }: { children: React.ReactNode }) {
  const [prefs, setPrefs] = useState<Prefs>(DEFAULTS);

  useEffect(() => {
    const p = readPrefs();
    setPrefs(p);
    applyPrefs(p);
  }, []);

  const set = useCallback((patch: Partial<Prefs>) => {
    setPrefs((prev) => {
      const next = { ...prev, ...patch };
      try { localStorage.setItem(KEY, JSON.stringify(next)); } catch { /* private mode */ }
      applyPrefs(next);
      return next;
    });
  }, []);

  const value = useMemo(() => ({ prefs, set }), [prefs, set]);
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export const usePrefs = () => useContext(Ctx);
