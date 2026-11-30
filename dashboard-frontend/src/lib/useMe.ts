"use client";

import { useQuery } from "@tanstack/react-query";

import { api } from "./api";

export function useMe() {
  const q = useQuery({ queryKey: ["me"], queryFn: api.me, staleTime: 60_000 });
  return { me: q.data, isAdmin: q.data?.role === "admin", loading: q.isLoading };
}
