import clsx from "clsx";
import type { CSSProperties, ElementType, ReactNode } from "react";

export type Corner = "tr" | "bl" | "br" | "tl" | "tr-bl";

interface Props {
  corner?: Corner;
  cut?: number;
  outline?: boolean;
  soft?: boolean;
  onAccent?: boolean;
  className?: string;
  innerClassName?: string;
  style?: CSSProperties;
  as?: ElementType;
  children?: ReactNode;
  [key: string]: unknown;
}

/**
 * The reference site's signature shape: a rectangle with one (or two)
 * diagonally cut corners, optionally drawn as a 1px outline.
 */
export function Chamfer({ corner = "bl", cut = 22, outline = true, soft = false, onAccent = false,
                          className, innerClassName, style, as: Tag = "div", children, ...rest }: Props) {
  const cutClass = `cut-${corner}`;
  if (!outline) {
    return (
      <Tag className={clsx(cutClass, className)} style={{ "--cut": `${cut}px`, ...style } as CSSProperties} {...rest}>
        {children}
      </Tag>
    );
  }
  return (
    <Tag className={clsx(soft ? "frame-soft" : "frame", cutClass, className)}
         style={{ "--cut": `${cut}px`, ...style } as CSSProperties} {...rest}>
      <div className={clsx("frame-inner", cutClass, onAccent && "on-accent", innerClassName)}
           style={{ "--cut": `${Math.max(0, cut - 0.42)}px` } as CSSProperties}>
        {children}
      </div>
    </Tag>
  );
}
