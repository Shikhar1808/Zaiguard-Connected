"use client";

import { useQuery } from "@tanstack/react-query";

import { CriticalBanner } from "@/components/shell/CriticalBanner";
import { Header } from "@/components/shell/Header";
import { Rail } from "@/components/shell/Rail";
import { api } from "@/lib/api";
import { LiveProvider } from "@/lib/live";

export default function AppLayout({ children }: { children: React.ReactNode }) {
  const me = useQuery({ queryKey: ["me"], queryFn: api.me, staleTime: 60_000 });
  return (
    <LiveProvider enabled={me.isSuccess}>
      <Rail />
      <div className="lg:pl-[var(--rail)]">
        <Header me={me.data} />
        <CriticalBanner />
        <main id="main">{children}</main>
      </div>
    </LiveProvider>
  );
}
