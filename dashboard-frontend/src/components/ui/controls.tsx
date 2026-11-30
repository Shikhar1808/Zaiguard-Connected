"use client";

import * as SwitchPrimitive from "@radix-ui/react-switch";
import clsx from "clsx";
import { forwardRef, type ButtonHTMLAttributes, type InputHTMLAttributes, type ReactNode,
         type SelectHTMLAttributes } from "react";

type Variant = "solid" | "outline" | "ghost" | "danger" | "accent";

export const Button = forwardRef<HTMLButtonElement, ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: Variant; size?: "sm" | "md" | "lg"; icon?: ReactNode;
}>(function Button({ variant = "solid", size = "md", icon, className, children, ...rest }, ref) {
  return (
    <button ref={ref} {...rest} className={clsx(
      "inline-flex items-center justify-center gap-2 font-medium transition-colors cut-br",
      "disabled:opacity-45 disabled:cursor-not-allowed",
      size === "sm" && "h-8 px-3 text-[13px] [--cut:8px]",
      size === "md" && "h-10 px-4 text-sm [--cut:10px]",
      size === "lg" && "h-12 px-6 text-base [--cut:12px]",
      variant === "solid" && "bg-ink text-bg hover:bg-ink-2",
      variant === "accent" && "bg-accent-ink text-accent hover:opacity-90",
      variant === "outline" && "bg-transparent text-ink shadow-[inset_0_0_0_1px_var(--line)] hover:bg-surface-2",
      variant === "ghost" && "bg-transparent text-ink-2 hover:text-ink hover:bg-surface-2",
      variant === "danger" && "bg-crit text-on-strong hover:opacity-90",
      className,
    )}>
      {icon}
      {children}
    </button>
  );
});

/** Square icon button, like the reference site's header buttons. */
export const IconButton = forwardRef<HTMLButtonElement, ButtonHTMLAttributes<HTMLButtonElement> & {
  filled?: boolean; label: string;
}>(function IconButton({ filled, label, className, children, ...rest }, ref) {
  return (
    <button ref={ref} aria-label={label} title={label} {...rest} className={clsx(
      "relative grid h-12 w-12 place-items-center rounded-[11px] border-2 border-ink transition-colors",
      filled ? "bg-ink text-bg hover:bg-ink-2" : "bg-bg text-ink hover:bg-surface-2",
      className,
    )}>
      {children}
    </button>
  );
});

export const Input = forwardRef<HTMLInputElement, InputHTMLAttributes<HTMLInputElement>>(
  function Input({ className, ...rest }, ref) {
    return <input ref={ref} {...rest} className={clsx(
      "h-10 bg-transparent px-3 text-sm text-ink placeholder:text-muted",
      !/(^|\s)w-/.test(className ?? "") && "w-full",
      "shadow-[inset_0_-1px_0_var(--line)] focus:shadow-[inset_0_-2px_0_var(--accent-ink)] outline-none",
      className,
    )} />;
  });

export function Select({ className, children, ...rest }: SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <select {...rest} className={clsx(
      "h-10 bg-transparent pr-7 pl-2 text-sm text-ink shadow-[inset_0_-1px_0_var(--line)] outline-none",
      "focus:shadow-[inset_0_-2px_0_var(--accent-ink)] [&>option]:bg-surface [&>option]:text-ink",
      className,
    )}>
      {children}
    </select>
  );
}

export function Field({ label, hint, children, className }: {
  label: string; hint?: string; children: ReactNode; className?: string;
}) {
  return (
    <label className={clsx("block", className)}>
      <span className="mb-1 block text-xs font-semibold uppercase tracking-[0.08em] text-muted">{label}</span>
      {children}
      {hint && <span className="mt-1 block text-xs text-muted">{hint}</span>}
    </label>
  );
}

export function Toggle({ checked, onChange, label, id }: {
  checked: boolean; onChange: (v: boolean) => void; label: string; id?: string;
}) {
  return (
    <SwitchPrimitive.Root id={id} checked={checked} onCheckedChange={onChange} aria-label={label}
      className="relative h-7 w-12 shrink-0 border-2 border-ink bg-surface-2 data-[state=checked]:bg-ink transition-colors">
      <SwitchPrimitive.Thumb className="block h-[18px] w-[18px] translate-x-[3px] bg-ink transition-transform
        data-[state=checked]:translate-x-[23px] data-[state=checked]:bg-bg" />
    </SwitchPrimitive.Root>
  );
}

export function Empty({ title, children, icon }: { title: string; children?: ReactNode; icon?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 px-6 py-14 text-center">
      {icon && <div className="mb-2 text-muted">{icon}</div>}
      <p className="font-display text-xl">{title}</p>
      {children && <div className="max-w-md text-sm text-muted">{children}</div>}
    </div>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return <div className={clsx("animate-pulse bg-surface-2", className)} aria-hidden />;
}

export function ErrorNote({ error }: { error: unknown }) {
  if (!error) return null;
  return (
    <p role="alert" className="border-l-2 border-crit bg-surface-2 px-3 py-2 text-sm text-crit">
      {error instanceof Error ? error.message : String(error)}
    </p>
  );
}

export function SectionTitle({ children, aside }: { children: ReactNode; aside?: ReactNode }) {
  return (
    <div className="mb-4 flex items-end justify-between gap-4 border-b border-line-soft pb-2">
      <h2 className="font-display text-2xl">{children}</h2>
      {aside}
    </div>
  );
}
