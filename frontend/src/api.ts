import { useEffect, useState } from "react";
export const changed = () => window.dispatchEvent(new Event("vault-change"));
export async function api<T>(
  path: string,
  method = "GET",
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const form = body instanceof FormData;
  const r = await fetch("/api" + path, {
    method,
    body: body === undefined ? undefined : form ? body : JSON.stringify(body),
    headers:
      body === undefined || form ? {} : { "Content-Type": "application/json" },
    signal,
  });
  const data = await r.json();
  if (!r.ok)
    throw Error(
      typeof data.detail === "string"
        ? data.detail
        : JSON.stringify(data.detail || r.statusText),
    );
  if (method !== "GET" && data?.xp_awarded?.length) {
    window.dispatchEvent(new CustomEvent("vault-xp", { detail: data.xp_awarded }));
    changed();
  }
  return data;
}
export async function write<T>(path: string, method: string, body?: unknown) {
  const result = await api<T>(path, method, body);
  if (!(result as { xp_awarded?: unknown[] } | null)?.xp_awarded?.length) changed();
  return result;
}
export function useLoad<T>(path: string | null) {
  const [version, rev] = useState(0),
    [res, set] = useState<{ path: string; value?: T; error?: string }>();
  useEffect(() => {
    const refresh = () => rev((v) => v + 1);
    window.addEventListener("vault-change", refresh);
    return () => window.removeEventListener("vault-change", refresh);
  }, []);
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    api<T>(path, "GET", undefined, controller.signal)
      .then((value) => set({ path, value }))
      .catch((e) => {
        if (!controller.signal.aborted) set({ path, error: String(e.message) });
      });
    return () => controller.abort();
  }, [path, version]);
  return res?.path === path ? res : undefined;
}
export const enc = encodeURIComponent;
export function report(error: unknown) {
  window.dispatchEvent(
    new CustomEvent("vault-error", {
      detail: error instanceof Error ? error.message : String(error),
    }),
  );
}
