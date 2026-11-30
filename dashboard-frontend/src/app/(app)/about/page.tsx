"use client";

import clsx from "clsx";
import { ArrowRight, BrainCircuit, Cctv, Gauge, LayoutDashboard, MessageSquareWarning, ScanEye } from "lucide-react";
import { useEffect, useState } from "react";

import { Glyph, Logo } from "@/components/icons";
import { Decor } from "@/components/shell/Page";
import { Chamfer } from "@/components/ui/Chamfer";
import { CONTACT_EMAIL, TEAM } from "@/content/team";

const STEPS = [
  { id: "detect", nav: "Detect", icon: <Cctv size={30} />, title: "Edge vision",
    text: "Each camera is read by an edge node that runs a YOLO detector and ByteTrack, so every person, dog and vehicle keeps a stable identity across frames." },
  { id: "detect-2", nav: "Detect", icon: <ScanEye size={30} />, title: "Behaviour classifiers",
    text: "Classifiers watch tracks over time: access outside allowed hours, a dog lunging at a person, and fights between people from pose skeletons. A road-accident model that names the crash type is integrated and waits for a crash trigger." },
  { id: "filter", nav: "Filter", icon: <Gauge size={30} />, title: "Five-layer alert engine",
    text: "Sensitivity gate, de-duplication, operator rules and semantic similarity strip noise before anything reaches a person; what survives is tiered by severity." },
  { id: "decide", nav: "Decide", icon: <LayoutDashboard size={30} />, title: "Operator dashboard",
    text: "Live alerts with evidence clips, one-click confirm or dismiss, and analytics that show how well the whole system is performing." },
  { id: "learn", nav: "Learn", icon: <MessageSquareWarning size={30} />, title: "Learning from decisions",
    text: "Every dismissal teaches the engine to suppress similar noise; every confirmation keeps a real incident visible." },
  { id: "learn-2", nav: "Learn", icon: <BrainCircuit size={30} />, title: "Privacy-preserving improvement",
    text: "Edge nodes improve a shared threat model with federated learning — only model weights travel, never video." },
];

const STACK = ["YOLO26 · ByteTrack", "FastAPI", "TimescaleDB", "Redis", "Qdrant", "Flower FL", "Next.js", "ECharts"];

function Silhouette() {
  return (
    <svg viewBox="0 0 120 120" className="h-full w-full" aria-hidden>
      <rect width="120" height="120" fill="currentColor" opacity=".08" />
      <circle cx="60" cy="46" r="20" fill="currentColor" opacity=".28" />
      <path d="M22 120c3-26 19-40 38-40s35 14 38 40" fill="currentColor" opacity=".28" />
    </svg>
  );
}

export default function AboutPage() {
  const [active, setActive] = useState("Detect");
  useEffect(() => {
    const els = STEPS.map((s) => document.getElementById(s.id)).filter(Boolean) as HTMLElement[];
    const io = new IntersectionObserver((entries) => {
      const v = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top)[0];
      if (v) setActive(STEPS.find((s) => s.id === v.target.id)?.nav ?? "Detect");
    }, { rootMargin: "-30% 0px -55% 0px" });
    els.forEach((e) => io.observe(e));
    return () => io.disconnect();
  }, []);

  return (
    <div className="relative">
      {/* hero — screenshot 1 */}
      <section className="px-4 pt-8 sm:px-8 lg:px-12">
        <div className="texture-dark flex min-h-[64vh] items-center justify-center"
             style={{ clipPath: "polygon(0 0,100% 0,100% 84%,56% 84%,56% 100%,19% 100%,6% 78%,6% 26%,0 26%)" }}>
          <h1 className="px-8 pb-[12%] text-center font-display text-[clamp(3rem,8vw,7.5rem)] font-light leading-[0.92] text-[#faf8f4]">
            We are<br />ZaiGuard
          </h1>
        </div>
      </section>

      {/* statement — screenshot 2 */}
      <section className="relative px-4 py-24 sm:px-8 lg:px-[12%]">
        <Decor className="bottom-10 right-[12%] w-64" />
        <p className="text-[clamp(1.6rem,3.6vw,3.3rem)] font-light leading-[1.18] text-muted">
          Because a camera that cries wolf is worse than no camera at all,<br />
          we built ZaiGuard: an edge-to-operator surveillance system that understands
          what it sees, filters what does not matter, and learns from every decision.
        </p>
        <p className="mt-12 text-[clamp(1.6rem,3.6vw,3.3rem)] font-semibold leading-[1.18] text-ink-2">
          Between vigilance and calm,<br />we decided not to choose.
        </p>
      </section>

      {/* how it works — screenshot 3 */}
      <section data-accent="mint" className="bg-accent px-4 py-20 text-accent-ink sm:px-8 lg:px-12">
        <div className="grid gap-12 lg:grid-cols-[1fr_1.6fr]">
          <div>
            <nav aria-label="How it works" className="sticky top-28 flex flex-wrap gap-x-5 gap-y-2 text-[clamp(1.2rem,2vw,1.7rem)] font-light">
              {["Detect", "Filter", "Decide", "Learn"].map((n) => (
                <a key={n} href={`#${STEPS.find((s) => s.nav === n)?.id}`} aria-current={active === n ? "page" : undefined} className="nav-link">{n}</a>
              ))}
            </nav>
          </div>
          <ol className="space-y-0">
            {STEPS.map((s, i) => (
              <li key={s.id} id={s.id} className={clsx("scroll-mt-32 border-t border-accent-ink/40 py-8",
                                                       i === STEPS.length - 1 && "border-b")}>
                <div className="flex gap-6 pl-1">
                  <span className="grid h-16 w-16 shrink-0 place-items-center rounded-[14px] border-2 border-current">{s.icon}</span>
                  <div>
                    <h3 className="text-[clamp(1.4rem,2.4vw,2.2rem)]">{s.title}</h3>
                    <p className="mt-3 max-w-xl text-[15px] opacity-85">{s.text}</p>
                  </div>
                </div>
              </li>
            ))}
          </ol>
        </div>
        <div className="mt-14 flex flex-wrap gap-6">
          {["unauth", "dog", "violence", "accident"].map((g, i) => (
            <span key={g} className="inline-flex items-center gap-3 text-lg">
              <span className="grid h-14 w-14 place-items-center rounded-[13px] border-2 border-current"><Glyph icon={g} size={30} /></span>
              {["Unauthorized access", "Dog attack", "Violence", "Road accident"][i]}
            </span>
          ))}
        </div>
      </section>

      {/* team — screenshot 4 */}
      <section data-accent="pink" className="bg-accent px-4 py-20 text-accent-ink sm:px-8 lg:px-12" aria-labelledby="team-title">
        <h2 id="team-title" className="font-display text-[clamp(2.2rem,4vw,3.6rem)]">The makers</h2>
        <p className="mt-3 max-w-2xl text-lg"><strong>Together</strong>, five people built ZaiGuard end to end — from the camera to the operator.</p>
        <ul className="mt-12 grid gap-8 sm:grid-cols-2 lg:grid-cols-5" data-testid="team">
          {TEAM.map((m, i) => (
            <li key={m.name + i}>
              <Chamfer outline={false} corner={i % 2 ? "tl" : "bl"} cut={48} className="aspect-square overflow-hidden grayscale">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                {m.photo ? <img src={m.photo} alt={m.name} className="h-full w-full object-cover" /> : <Silhouette />}
              </Chamfer>
              <div className="mt-5 border-t border-current pt-4">
                <p className="text-xl font-semibold">{m.name}</p>
                <p className="text-lg">{m.role}</p>
                {m.link && <a href={m.link.href} className="mt-1 inline-flex items-center gap-1 font-semibold hover:underline">{m.link.label} <ArrowRight size={15} /></a>}
              </div>
            </li>
          ))}
        </ul>
      </section>

      {/* stack — screenshot 5 */}
      <section className="relative px-4 py-20 sm:px-8 lg:px-12">
        <h2 className="mb-10 font-display text-[clamp(2rem,3.4vw,3rem)]">Built with</h2>
        <ul className="grid grid-cols-2 gap-5 md:grid-cols-4">
          {STACK.map((t, i) => (
            <li key={t}>
              <Chamfer corner={(["bl", "tr", "br", "tl"] as const)[i % 4]} cut={44} className="aspect-[4/3]"
                       innerClassName="grid place-items-center p-4 text-center">
                <span className="font-display text-[clamp(1.1rem,2vw,1.8rem)]">{t}</span>
              </Chamfer>
            </li>
          ))}
        </ul>
        <Decor className="bottom-0 right-[18%] w-72" />
      </section>

      {/* contact — screenshot 6 */}
      <section className="bg-[linear-gradient(90deg,#efd9da,#f8c3cb_45%,#fcd9c4)] px-4 py-24 text-center text-[#1e1e1b] sm:px-8">
        <p className="text-lg">Questions about the project? Let’s talk.</p>
        <a href={`mailto:${CONTACT_EMAIL}`} className="mt-4 inline-block font-display text-[clamp(1.6rem,5vw,4.4rem)] hover:underline">{CONTACT_EMAIL}</a>
      </section>
      <footer className="flex flex-wrap items-center justify-between gap-6 border-t border-line-soft px-4 py-8 sm:px-8 lg:px-12">
        <div className="flex items-center gap-4"><Logo size={56} /><span>© {new Date().getFullYear()} ZaiGuard — capstone project</span></div>
        <span className="text-sm text-muted">Edge AI · Alert engine · Federated learning · Dashboard</span>
      </footer>
    </div>
  );
}
