import { Badge } from "@/components/ui/badge"
import type { TraceItem } from "@/lib/api"

export function TraceList({ trace }: { trace: TraceItem[] }) {
  if (!trace.length) return <p className="text-sm text-muted-foreground">Chưa có trace.</p>
  return (
    <ol className="flex flex-col gap-2 text-sm">
      {trace.map((t, i) => (
        <li key={i} className="flex items-start gap-2">
          <Badge variant="secondary" className="shrink-0">{t.agent}</Badge>
          <span className="flex-1">{t.action}</span>
          <span className="text-xs tabular-nums text-muted-foreground">{t.ms} ms</span>
        </li>
      ))}
    </ol>
  )
}
