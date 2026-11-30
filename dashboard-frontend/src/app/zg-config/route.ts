import { NextResponse } from "next/server";

// Runtime config for the browser (no rebuild needed to change ports).
export const dynamic = "force-dynamic";

export function GET() {
  return NextResponse.json({ wsPort: process.env.BACKEND_WS_PORT || "8100" });
}
