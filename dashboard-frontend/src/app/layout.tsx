import type { Metadata, Viewport } from "next";
import { Jura, Manrope } from "next/font/google";

import "./globals.css";
import { Providers } from "./providers";

// Body: Manrope (as on the reference site). Titles: Jura — a free, squared
// monoline display face in the spirit of the reference's licensed "Skyfire".
const manrope = Manrope({ subsets: ["latin"], variable: "--font-manrope", display: "swap" });
const display = Jura({ subsets: ["latin"], weight: ["300", "400", "500"], variable: "--font-display-face", display: "swap" });

export const metadata: Metadata = {
  title: { default: "ZaiGuard", template: "%s · ZaiGuard" },
  description: "ZaiGuard — AI surveillance alerts, review and analytics",
};

export const viewport: Viewport = {
  themeColor: [{ media: "(prefers-color-scheme: light)", color: "#faf8f4" },
               { media: "(prefers-color-scheme: dark)", color: "#141412" }],
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning className={`${manrope.variable} ${display.variable}`}>
      <body className="min-h-screen">
        <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-[100] focus:bg-ink focus:px-4 focus:py-2 focus:text-bg">
          Skip to content
        </a>
        <Providers>{children}</Providers>
      </body>
    </html>
  );
}
