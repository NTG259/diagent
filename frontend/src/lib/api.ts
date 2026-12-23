export async function api<T = any>(path: string, body?: unknown): Promise<T> {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {})
  const data = await r.json()
  if (!r.ok) {
    const d = data.detail
    throw new Error(typeof d === "string" ? d : d?.errors ? d.errors.join("; ") : JSON.stringify(d))
  }
  return data
}
export type TraceItem = { agent: string; action: string; ms: number }
export type Source = { url: string; title: string; source: string; score: number }
