import clsx from "clsx";
import type { ReactNode } from "react";

/** Faint wandering polygon outline, the reference site's background motif. */
export function Decor({ className }: { className?: string }) {
  return (
    <svg aria-hidden viewBox="0 0 260 220" className={clsx("drift pointer-events-none absolute text-line-soft", className)}
         fill="none" stroke="currentColor" strokeWidth="1">
      <path d="M40 40 L150 10 L245 70 L230 170 L120 210 L20 150 Z" />
    </svg>
  );
}

export function PageHeader({ title, lede, actions, eyebrow }: {
  title: ReactNode; lede?: ReactNode; actions?: ReactNode; eyebrow?: ReactNode;
}) {
  return (
    <div className="relative mb-10 flex flex-wrap items-end justify-between gap-6">
      <div className="max-w-3xl">
        {eyebrow && <p className="mb-3 text-xs font-semibold uppercase tracking-[0.16em] text-muted">{eyebrow}</p>}
        <h1 className="font-display text-[clamp(2.4rem,5.5vw,4.6rem)] leading-[0.95] text-accent-ink">{title}</h1>
        {lede && <p className="lede mt-4 text-[clamp(1.05rem,1.6vw,1.45rem)]">{lede}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-3">{actions}</div>}
    </div>
  );
}

/** Page body with an accent theme (like the reference site's coloured sections). */
export function PageBody({ accent, children, className }: {
  accent?: "mint" | "pink" | "yellow"; children: ReactNode; className?: string;
}) {
  return (
    <div data-accent={accent} className={clsx("relative min-h-[calc(100vh-81px)] overflow-hidden bg-accent px-4 pb-20 pt-10 sm:px-8 lg:px-12", className)}>
      <Decor className="right-[6%] top-24 w-64 opacity-70" />
      <div className="relative">{children}</div>
    </div>
  );
}
