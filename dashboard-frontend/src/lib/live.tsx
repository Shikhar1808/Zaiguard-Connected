"use client";

/**
 * One WebSocket to dashboard-backend (/ws/events) for the whole app.
 *  - new / reviewed alerts refresh the affected queries
 *  - CRITICAL alerts raise the banner and play the chime
 *  - camera status and health are kept for the header and camera grid
 */
import { useQueryClient } from "@tanstack/react-query";
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";

import { playCriticalChime } from "./sound";
import { usePrefs } from "./prefs";
import type { LiveMessage, Tier } from "./types";

export type LiveStatus = "connecting" | "live" | "offline";

export interface LiveAlert {
  alert_id: string; pipeline: string; tier: Tier; camera_id: string; timestamp: string; seenAt: number;
}

interface LiveState {
  status: LiveStatus;
  feed: LiveAlert[];
  unseen: number;
  markSeen: () => void;
  critical: LiveAlert | null;
  dismissCritical: () => void;
  cameras: Record<string, any>;
  engineOk: boolean | null;
}

const LiveCtx = createContext<LiveState>({
  status: "offline", feed: [], unseen: 0, markSeen: () => {}, critical: null, dismissCritical: () => {},
  cameras: {}, engineOk: null,
});

export function wsUrl(port: string, loc: Location = window.location): string {
  const proto = loc.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${loc.hostname}:${port}/ws/events`;
}

export function LiveProvider({ children, enabled = true }: { children: React.ReactNode; enabled?: boolean }) {
  const qc = useQueryClient();
  const { prefs } = usePrefs();
  const soundRef = useRef(prefs.sound);
  soundRef.current = prefs.sound;

  const [status, setStatus] = useState<LiveStatus>("connecting");
  const [feed, setFeed] = useState<LiveAlert[]>([]);
  const [unseen, setUnseen] = useState(0);
  const [critical, setCritical] = useState<LiveAlert | null>(null);
  const [cameras, setCameras] = useState<Record<string, any>>({});
  const [engineOk, setEngineOk] = useState<boolean | null>(null);
  const pending = useRef<Set<string>>(new Set());
  const flushTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const invalidate = useCallback((...keys: string[]) => {
    keys.forEach((k) => pending.current.add(k));
    if (flushTimer.current) return;
    flushTimer.current = setTimeout(() => {
      pending.current.forEach((k) => qc.invalidateQueries({ queryKey: [k] }));
      pending.current.clear();
      flushTimer.current = null;
    }, 600);
  }, [qc]);

  const handle = useCallback((msg: LiveMessage) => {
    if (msg.type === "alert.created") {
      const a = msg.alert;
      const live: LiveAlert = { alert_id: a.alert_id, pipeline: a.pipeline, tier: a.tier,
                                camera_id: a.camera_id, timestamp: String(a.timestamp), seenAt: Date.now() };
      setFeed((f) => [live, ...f.filter((x) => x.alert_id !== live.alert_id)].slice(0, 25));
      setUnseen((n) => n + 1);
      if (a.tier === "CRITICAL") {
        setCritical(live);
        if (soundRef.current) playCriticalChime();
      }
      invalidate("alerts", "overview", "analytics", "camera", "cameras");
    } else if (msg.type === "alert.updated") {
      qc.invalidateQueries({ queryKey: ["alert", msg.alert.alert_id] });
      invalidate("alerts", "overview", "analytics");
    } else if (msg.type === "cameras.status") {
      setCameras(Object.fromEntries(msg.cameras.map((c: any) => [c.camera_id, c])));
      invalidate("cameras");
    } else if (msg.type === "health") {
      setEngineOk(Boolean(msg.engine?.ok));
    }
  }, [invalidate, qc]);

  useEffect(() => {
    if (!enabled) return;
    let ws: WebSocket | null = null;
    let stopped = false;
    let retry = 0;
    let ping: ReturnType<typeof setInterval> | null = null;
    let reconnect: ReturnType<typeof setTimeout> | null = null;

    const connect = async () => {
      let port = "8100";
      try { port = (await (await fetch("/zg-config")).json()).wsPort || port; } catch { /* default */ }
      if (stopped) return;
      setStatus("connecting");
      ws = new WebSocket(wsUrl(port));
      ws.onopen = () => {
        retry = 0;
        setStatus("live");
        ping = setInterval(() => ws?.readyState === WebSocket.OPEN && ws.send("ping"), 25000);
      };
      ws.onmessage = (e) => {
        try { handle(JSON.parse(e.data)); } catch { /* ignore malformed */ }
      };
      ws.onclose = () => {
        if (ping) clearInterval(ping);
        if (stopped) return;
        setStatus("offline");
        reconnect = setTimeout(connect, Math.min(15000, 1000 * 2 ** retry++));
      };
    };
    connect();
    return () => {
      stopped = true;
      if (ping) clearInterval(ping);
      if (reconnect) clearTimeout(reconnect);
      ws?.close();
    };
  }, [enabled, handle]);

  const value = useMemo<LiveState>(() => ({
    status, feed, unseen, cameras, engineOk, critical,
    markSeen: () => setUnseen(0),
    dismissCritical: () => setCritical(null),
  }), [status, feed, unseen, cameras, engineOk, critical]);

  return <LiveCtx.Provider value={value}>{children}</LiveCtx.Provider>;
}

export const useLive = () => useContext(LiveCtx);
