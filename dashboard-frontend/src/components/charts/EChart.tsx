"use client";

import { useTheme } from "next-themes";
import { useEffect, useRef, useState } from "react";

import { readPalette, type Palette } from "@/lib/charts";
import { Skeleton } from "../ui/controls";

/**
 * Lazy-loaded ECharts canvas. `build` receives the current theme palette
 * (read from CSS variables of this element, so page accents apply) and is
 * re-run on theme or data change.
 */
export function EChart({ build, height = 300, label, deps = [] }: {
  build: (p: Palette) => any; height?: number; label: string; deps?: unknown[];
}) {
  const el = useRef<HTMLDivElement>(null);
  const chart = useRef<any>(null);
  const [ready, setReady] = useState(false);
  const { resolvedTheme } = useTheme();

  useEffect(() => {
    let disposed = false;
    let ro: ResizeObserver | null = null;
    (async () => {
      const echarts = await import("echarts");
      if (disposed || !el.current) return;
      chart.current = chart.current ?? echarts.init(el.current, undefined, { renderer: "canvas" });
      chart.current.setOption(build(readPalette(el.current)), true);
      setReady(true);
      ro = new ResizeObserver(() => chart.current?.resize());
      ro.observe(el.current);
    })();
    return () => { disposed = true; ro?.disconnect(); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [resolvedTheme, ...deps]);

  useEffect(() => () => { chart.current?.dispose(); chart.current = null; }, []);

  return (
    <div role="img" aria-label={label} className="relative w-full" style={{ height }}>
      <div ref={el} className="absolute inset-0" data-chart={label} />
      {!ready && <Skeleton className="pointer-events-none absolute inset-0 opacity-40" />}
    </div>
  );
}
