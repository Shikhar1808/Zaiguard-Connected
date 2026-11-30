"use client";

import { ArrowRight, Eye, EyeOff } from "lucide-react";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useState } from "react";

import { Logo } from "@/components/icons";
import { Decor } from "@/components/shell/Page";
import { Button, ErrorNote, Field, Input } from "@/components/ui/controls";
import { api } from "@/lib/api";

// Stepped shape of the reference hero; the bottom-right notch holds the form.
const HERO_SHAPE = "lg:[clip-path:polygon(0_0,100%_0,100%_56%,58%_56%,58%_100%,19%_100%,6%_80%,6%_24%,0_24%)]";

function LoginForm() {
  const router = useRouter();
  const params = useSearchParams();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [show, setShow] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await api.login(username.trim(), password);
      const next = params.get("next");
      router.replace(next && next.startsWith("/") && !next.startsWith("//") ? next : "/");
    } catch (err) {
      setError(err);
      setBusy(false);
    }
  };

  return (
    <form onSubmit={submit} className="space-y-5" aria-label="Sign in">
      <Field label="Username">
        <Input autoComplete="username" value={username} onChange={(e) => setUsername(e.target.value)} required autoFocus name="username" />
      </Field>
      <Field label="Password">
        <div className="relative">
          <Input type={show ? "text" : "password"} autoComplete="current-password" value={password}
                 onChange={(e) => setPassword(e.target.value)} required name="password" className="pr-10" />
          <button type="button" onClick={() => setShow(!show)} aria-label={show ? "Hide password" : "Show password"}
                  className="absolute right-1 top-2 text-muted hover:text-ink">
            {show ? <EyeOff size={18} /> : <Eye size={18} />}
          </button>
        </div>
      </Field>
      <ErrorNote error={error} />
      <Button type="submit" size="lg" disabled={busy || !username || !password} className="w-full"
              icon={<ArrowRight size={18} />}>
        {busy ? "Signing in…" : "Sign in"}
      </Button>
    </form>
  );
}

export default function LoginPage() {
  return (
    <div className="min-h-screen">
      <aside className="fixed inset-y-0 left-0 hidden w-[var(--rail)] flex-col items-center border-r border-line-soft lg:flex" aria-hidden>
        <div className="mt-9"><Logo size={80} /></div>
        <div className="mt-8 flex-1 overflow-hidden">
          <div className="rail-word animate font-display text-[86px] leading-none">
            {"zaiguard  surveillance  alert  system  ·  ".repeat(4)}
          </div>
        </div>
      </aside>

      <main id="main" className="relative px-4 pb-12 pt-8 sm:px-8 lg:pl-[calc(var(--rail)+2.5rem)] lg:pr-12">
        <div className="mb-6 flex items-center gap-3 lg:hidden"><Logo size={52} /></div>
        <div className="relative">
          <div className={`texture-dark relative overflow-hidden px-8 py-14 lg:min-h-[82vh] lg:px-0 lg:py-0 ${HERO_SHAPE}`}>
            <div className="text-[#faf8f4] lg:absolute lg:left-[13%] lg:top-[9%] lg:w-[48%]">
              <p className="mb-6 text-sm uppercase tracking-[0.3em] opacity-70">Edge AI · Alert intelligence</p>
              <h1 className="font-display text-[clamp(3rem,7.2vw,8rem)] font-light leading-[0.9]">
                We are<br />ZaiGuard
              </h1>
              <p className="mt-6 max-w-sm text-lg font-light opacity-80">
                Cameras that understand what they see — and only interrupt you when it matters.
              </p>
            </div>
          </div>

          <div className="relative z-10 mt-8 w-full lg:absolute lg:right-0 lg:top-[60%] lg:mt-0 lg:w-[38%]">
            <h2 className="font-display text-4xl">Sign in</h2>
            <p className="lede mb-6 mt-2">Operators and administrators only.</p>
            <Suspense><LoginForm /></Suspense>
          </div>
        </div>
        <Decor className="-bottom-10 left-[30%] w-72" />
      </main>
    </div>
  );
}
