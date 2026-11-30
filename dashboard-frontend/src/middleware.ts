import { NextResponse, type NextRequest } from "next/server";

// Pages need a session; the backend still verifies it on every API call.
export function middleware(req: NextRequest) {
  if (req.cookies.get("zg_session")) return NextResponse.next();
  const url = req.nextUrl.clone();
  url.pathname = "/login";
  url.search = `?next=${encodeURIComponent(req.nextUrl.pathname + req.nextUrl.search)}`;
  return NextResponse.redirect(url);
}

export const config = {
  matcher: ["/((?!login|api|zg-config|_next|favicon.ico|.*\\.(?:svg|png|jpg|ico|webmanifest)$).*)"],
};
