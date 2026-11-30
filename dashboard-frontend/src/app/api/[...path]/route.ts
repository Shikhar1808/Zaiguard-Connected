import type { NextRequest } from "next/server";

/**
 * Same-origin proxy: browser -> Next (/api/*) -> dashboard-backend.
 * Keeps the session cookie first-party (no CORS) and reads BACKEND_URL at
 * runtime, so ports can change without rebuilding the frontend.
 * Streams bodies both ways (video clips, CSV) and forwards Range requests.
 */
export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const HOP_BY_HOP = ["host", "connection", "keep-alive", "transfer-encoding", "upgrade", "content-length"];

function backend(): string {
  return (process.env.BACKEND_URL || "http://127.0.0.1:8100").replace(/\/$/, "");
}

async function proxy(req: NextRequest, ctx: { params: Promise<{ path: string[] }> }): Promise<Response> {
  const { path } = await ctx.params;
  const target = `${backend()}/api/${path.map(encodeURIComponent).join("/")}${req.nextUrl.search}`;
  const headers = new Headers(req.headers);
  HOP_BY_HOP.forEach((h) => headers.delete(h));
  const init: RequestInit & { duplex?: "half" } = { method: req.method, headers, redirect: "manual", cache: "no-store" };
  if (!["GET", "HEAD"].includes(req.method)) {
    init.body = req.body;
    init.duplex = "half";
  }
  let res: Response;
  try {
    res = await fetch(target, init);
  } catch {
    return Response.json({ detail: "Dashboard backend is unreachable" }, { status: 502 });
  }
  const out = new Headers(res.headers);
  // fetch() already decoded any compression; don't let the browser decode again
  out.delete("content-encoding");
  if (res.headers.get("content-encoding")) out.delete("content-length");
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: out });
}

export { proxy as DELETE, proxy as GET, proxy as HEAD, proxy as PATCH, proxy as POST, proxy as PUT };
