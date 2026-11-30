"use client";

import * as Dialog from "@radix-ui/react-dialog";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Check, X } from "lucide-react";
import { useEffect, useState } from "react";

import { api } from "@/lib/api";
import type { Alert } from "@/lib/types";
import { Button, ErrorNote } from "../ui/controls";

/** Confirm / dismiss an alert. Dismiss asks: 24 h or permanent suppression. */
export function FeedbackActions({ alert, size = "md", onDone, shortcuts = false }: {
  alert: Pick<Alert, "alert_id" | "status" | "camera_id" | "pipeline_meta">; size?: "sm" | "md"; onDone?: () => void;
  shortcuts?: boolean;
}) {
  const qc = useQueryClient();
  const [open, setOpen] = useState(false);
  const m = useMutation({
    mutationFn: ({ action, permanent }: { action: "confirm" | "dismiss"; permanent?: boolean }) =>
      api.feedback(alert.alert_id, action, permanent),
    onSuccess: () => {
      setOpen(false);
      ["alerts", "overview", "analytics", "rules", "camera"].forEach((k) => qc.invalidateQueries({ queryKey: [k] }));
      qc.invalidateQueries({ queryKey: ["alert", alert.alert_id] });
      onDone?.();
    },
  });

  // Keyboard: C = confirm, D = dismiss (ignored while typing in a field)
  useEffect(() => {
    if (!shortcuts || alert.status !== "pending") return;
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (e.ctrlKey || e.metaKey || e.altKey || /INPUT|TEXTAREA|SELECT/.test(t.tagName) || t.isContentEditable) return;
      if (e.key === "c" || e.key === "C") m.mutate({ action: "confirm" });
      if (e.key === "d" || e.key === "D") setOpen(true);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [shortcuts, alert.status, m]);

  if (alert.status !== "pending") return null;
  return (
    <div className="flex flex-wrap items-center gap-2" onClick={(e) => e.stopPropagation()}>
      <Button size={size} variant="solid" icon={<Check size={15} />} disabled={m.isPending}
              onClick={() => m.mutate({ action: "confirm" })} aria-label="Confirm alert">
        Confirm
      </Button>
      <Dialog.Root open={open} onOpenChange={setOpen}>
        <Dialog.Trigger asChild>
          <Button size={size} variant="outline" icon={<X size={15} />} disabled={m.isPending} aria-label="Dismiss alert">
            Dismiss
          </Button>
        </Dialog.Trigger>
        <Dialog.Portal>
          <Dialog.Overlay className="fixed inset-0 z-50 bg-[var(--overlay)]" />
          <Dialog.Content className="fixed left-1/2 top-1/2 z-50 w-[min(92vw,480px)] -translate-x-1/2 -translate-y-1/2 border-2 border-ink bg-bg p-7 cut-br [--cut:24px]">
            <Dialog.Title className="font-display text-3xl">Dismiss this alert?</Dialog.Title>
            <Dialog.Description className="mt-3 text-sm text-ink-2">
              The alert engine will learn from this: similar <strong>{alert.pipeline_meta.label.toLowerCase()}</strong> alerts
              from <strong>{alert.camera_id}</strong> will be suppressed.
            </Dialog.Description>
            <div className="mt-6 grid gap-3">
              <Button variant="solid" disabled={m.isPending} onClick={() => m.mutate({ action: "dismiss", permanent: false })}>
                Dismiss — suppress similar alerts for 24 hours
              </Button>
              <Button variant="outline" disabled={m.isPending} onClick={() => m.mutate({ action: "dismiss", permanent: true })}>
                Dismiss permanently
              </Button>
              <Dialog.Close asChild><Button variant="ghost">Cancel</Button></Dialog.Close>
            </div>
            <div className="mt-3"><ErrorNote error={m.error} /></div>
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
      {m.error && !open ? <ErrorNote error={m.error} /> : null}
    </div>
  );
}
