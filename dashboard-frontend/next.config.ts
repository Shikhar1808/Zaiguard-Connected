import type { NextConfig } from "next";

// /api/* is proxied to dashboard-backend by src/app/api/[...path]/route.ts
// (runtime BACKEND_URL — no rebuild needed to change ports).
const config: NextConfig = {
  reactStrictMode: true,
  poweredByHeader: false,
};

export default config;
