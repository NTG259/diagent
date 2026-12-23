import { useEffect, useRef, useState } from "react"
import { SendIcon } from "lucide-react"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Input } from "@/components/ui/input"
import { ScrollArea } from "@/components/ui/scroll-area"
import { Separator } from "@/components/ui/separator"
import { Skeleton } from "@/components/ui/skeleton"
import { Markdown } from "@/components/markdown"
import { TraceList } from "@/components/trace-list"
import { api, type Source, type TraceItem } from "@/lib/api"
import { cn } from "@/lib/utils"

type Msg = { role: "user" | "bot"; text: string; blocked?: boolean; pending?: boolean }
const SUGGEST = [
  "Triệu chứng của bệnh tiểu đường là gì?",
  "Đường huyết lúc đói 130 mg/dL có sao không?",
  "Người tiểu đường nên ăn gì?",
  "Tôi có nên tăng liều metformin không?",
  "Xử trí hạ đường huyết thế nào?",
]
const WELCOME =
  "Xin chào! Tôi là **PTIT-DIA-AGENT**. Câu hỏi của bạn sẽ đi qua Rule Agent → Knowledge Agent (Neo4j + RAG) → Explanation Agent → Audit Agent. Hãy thử một câu hỏi gợi ý bên dưới."

export function ChatTab() {
  const [msgs, setMsgs] = useState<Msg[]>([{ role: "bot", text: WELCOME }])
  const [history, setHistory] = useState<{ role: string; content: string }[]>([])
  const [trace, setTrace] = useState<TraceItem[]>([])
  const [sources, setSources] = useState<Source[]>([])
  const [q, setQ] = useState("")
  const [busy, setBusy] = useState(false)
  const end = useRef<HTMLDivElement>(null)
  useEffect(() => { end.current?.scrollIntoView({ behavior: "smooth" }) }, [msgs])

  async function ask(question: string) {
    if (busy || question.trim().length < 2) return
    setBusy(true)
    setMsgs((m) => [...m, { role: "user", text: question }, { role: "bot", text: "", pending: true }])
    const set = (patch: Msg) => setMsgs((m) => [...m.slice(0, -1), patch])
    try {
      const r = await api("/api/chat", { question, history: history.slice(-10) })
      const blocked = r.trace.some((t: TraceItem) => t.agent === "Rule Agent" && t.action.startsWith("chặn"))
      set({ role: "bot", text: r.answer, blocked })
      setTrace(r.trace)
      setSources(r.sources || [])
      setHistory((h) => [...h, { role: "user", content: question }, { role: "assistant", content: r.answer.slice(0, 1500) }])
    } catch (e) {
      set({ role: "bot", text: "Lỗi: " + (e as Error).message, blocked: true })
    }
    setBusy(false)
  }

  return (
    <div className="grid gap-4 lg:grid-cols-[1fr_360px]">
      <Card className="h-[calc(100svh-14rem)] min-h-[480px]">
        <CardHeader>
          <CardTitle>Hỏi đáp kiến thức có trích dẫn</CardTitle>
          <CardDescription>Câu trả lời được trích xuất từ kho tri thức, kèm nguồn tham khảo.</CardDescription>
        </CardHeader>
        <CardContent className="flex min-h-0 flex-1 flex-col gap-3">
          <ScrollArea className="min-h-0 flex-1 pr-3">
            <div className="flex flex-col gap-3">
              {msgs.map((m, i) => (
                <div
                  key={i}
                  className={cn(
                    "max-w-[85%] rounded-xl px-3 py-2",
                    m.role === "user" ? "self-end bg-primary text-primary-foreground" : "self-start bg-muted",
                    m.blocked && "bg-destructive/10 text-destructive"
                  )}
                >
                  {m.pending ? (
                    <div className="flex w-48 flex-col gap-2"><Skeleton className="h-3" /><Skeleton className="h-3 w-3/4" /></div>
                  ) : (
                    <Markdown text={m.text} />
                  )}
                </div>
              ))}
              <div ref={end} />
            </div>
          </ScrollArea>
          <div className="flex flex-wrap gap-2">
            {SUGGEST.map((s) => (
              <Button key={s} variant="outline" size="sm" disabled={busy} onClick={() => ask(s)}>{s}</Button>
            ))}
          </div>
          <form className="flex gap-2" onSubmit={(e) => { e.preventDefault(); const v = q; setQ(""); ask(v) }}>
            <Input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Nhập câu hỏi về đái tháo đường…" autoComplete="off" />
            <Button type="submit" disabled={busy}><SendIcon data-icon="inline-start" />Gửi</Button>
          </form>
        </CardContent>
      </Card>
      <Card>
        <CardHeader><CardTitle>Trace các agent</CardTitle></CardHeader>
        <CardContent className="flex flex-col gap-4">
          <TraceList trace={trace} />
          <Separator />
          <div>
            <h3 className="mb-2 text-sm font-medium">Nguồn tham khảo</h3>
            {sources.length === 0 ? (
              <p className="text-sm text-muted-foreground">Không có</p>
            ) : (
              <ol className="flex flex-col gap-2 text-sm">
                {sources.map((s, i) => (
                  <li key={i}>
                    <a className="text-primary underline-offset-4 hover:underline" href={s.url} target="_blank" rel="noopener noreferrer">[{i + 1}] {s.title}</a>
                    <div className="text-xs text-muted-foreground">{s.source} · sim={s.score}</div>
                  </li>
                ))}
              </ol>
            )}
          </div>
        </CardContent>
      </Card>
    </div>
  )
}
