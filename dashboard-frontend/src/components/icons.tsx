/**
 * Line icons for each anomaly type, drawn in the reference site's style
 * (monoline glyph inside a rounded-square outline). Unknown pipelines get the
 * generic glyph, so a new pipeline renders correctly with no code change.
 */
import clsx from "clsx";

const GLYPHS: Record<string, React.ReactNode> = {
  // person stepping through a barrier — unauthorized access
  unauth: (
    <>
      <path d="M5 21V4.5h7" />
      <path d="M5 4.5 3 3" />
      <circle cx="15.5" cy="5.5" r="1.6" />
      <path d="m13.5 21 1.6-5.4-2.3-2.6.9-4 2.9 2.4 2.4.6" />
      <path d="m15.1 15.6 2.9 1.6v3.8" />
      <path d="M8.5 12h-3.5" />
    </>
  ),
  // dog head facing left with open mouth — dog attack
  dog: (
    <>
      <path d="M17.5 5.2 19.8 3l.7 4.6" />
      <path d="M20.5 7.6c.9 1.6.9 3.6-.2 5.2L18 15.6V20" />
      <path d="M17.5 5.2C15 4.6 12.4 5.5 11 7.6L9.3 10H5.4c-1 0-1.9.8-1.9 1.9 0 .9.6 1.6 1.5 1.8l3.3.6" />
      <path d="m8.3 14.3 1.4 2.2 2.1-1.6" />
      <path d="M12 20v-4.1" />
      <circle cx="14.6" cy="9" r=".8" fill="currentColor" stroke="none" />
    </>
  ),
  // two figures with an impact burst — violence
  violence: (
    <>
      <circle cx="6" cy="5" r="1.6" />
      <circle cx="18" cy="5" r="1.6" />
      <path d="M6 21v-6l-2-1.5V9.5L6 8l4 3" />
      <path d="M18 21v-6l2-1.5V9.5L18 8l-4 3" />
      <path d="m12 7.2.6 1.7 1.8-.5-1 1.6 1.4 1.2-1.8.2v1.8L12 11.9l-1 1.3V11.4l-1.8-.2 1.4-1.2-1-1.6 1.8.5Z" />
    </>
  ),
  // two vehicles meeting with impact lines — road accident
  accident: (
    <>
      <path d="M2.5 16.5v-3l1.6-3.4h4.6l1.8 3.4h.5v3" />
      <path d="M21.5 19.5v-3l-1.6-3.4h-3.6l-1.8 3.4v3" />
      <circle cx="5" cy="17" r="1.2" />
      <circle cx="8.8" cy="17" r="1.2" />
      <circle cx="16.4" cy="20" r="1.2" />
      <path d="m12.6 7.5.5 2.5M15.5 6.5 14 9M9.8 7.2l1.8 2" />
    </>
  ),
  // alert triangle — anything not listed
  generic: (
    <>
      <path d="M12 3 2.5 20h19Z" />
      <path d="M12 9.5v5" />
      <circle cx="12" cy="17.2" r=".8" fill="currentColor" stroke="none" />
    </>
  ),
};

export function knownGlyph(icon: string): boolean {
  return icon in GLYPHS;
}

export function Glyph({ icon, size = 22, className }: { icon: string; size?: number; className?: string }) {
  return (
    <svg viewBox="0 0 24 24" width={size} height={size} fill="none" stroke="currentColor" strokeWidth={1.6}
         strokeLinecap="round" strokeLinejoin="round" className={className} aria-hidden data-icon={knownGlyph(icon) ? icon : "generic"}>
      {GLYPHS[icon] ?? GLYPHS.generic}
    </svg>
  );
}

export function PipelineIcon({ icon, label, size = 44, className }: {
  icon: string; label?: string; size?: number; className?: string;
}) {
  return (
    <span role={label ? "img" : undefined} aria-label={label} title={label}
          className={clsx("inline-grid shrink-0 place-items-center rounded-[22%] border-2 border-current", className)}
          style={{ width: size, height: size }}>
      <Glyph icon={icon} size={Math.round(size * 0.58)} />
    </span>
  );
}

/** Stacked "zai / gua / rd" logo block with a cut corner, like "par / cel / les". */
export function Logo({ size = 80, className }: { size?: number; className?: string }) {
  return (
    <span className={clsx("cut-br inline-flex flex-col justify-center gap-[0.04em] bg-ink pl-[15%] font-display font-medium leading-[1.05] text-bg", className)}
          style={{ width: size, height: size, fontSize: size * 0.21, ["--cut" as string]: `${size * 0.16}px` }}
          aria-label="ZaiGuard" role="img">
      <span aria-hidden>zai</span>
      <span aria-hidden className="pl-[10%]">gua</span>
      <span aria-hidden>rd</span>
    </span>
  );
}
