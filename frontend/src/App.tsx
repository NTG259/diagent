import { useEffect, useState } from "react"
import { Badge } from "@/components/ui/badge"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { api } from "@/lib/api"
import { AssessTab } from "@/tabs/assess-tab"
import { ChatTab } from "@/tabs/chat-tab"
import { ForecastTab } from "@/tabs/forecast-tab"
import { GraphTab } from "@/tabs/graph-tab"
import { ModelsTab } from "@/tabs/models-tab"

const NAV = [
  { v: "chat", title: "Tư vấn", desc: "Hỏi đáp kiến thức có trích dẫn" },
  { v: "assess", title: "Đánh giá nguy cơ", desc: "Phân tích hồ sơ bằng hệ đa agent" },
  { v: "forecast", title: "Dự báo đường huyết", desc: "Dự báo các lần đo tiếp theo" },
  { v: "graph", title: "Đồ thị tri thức", desc: "Quan hệ giữa các thực thể y khoa" },
  { v: "models", title: "Mô hình", desc: "Kết quả đánh giá các mô hình" },
]

// Bronze-drum (trống đồng) emblem: concentric rings around a rayed star
function Drum({ className }: { className?: string }) {
  const rays = Array.from({ length: 14 }, (_, i) => (i * 360) / 14)
  return (
    <svg viewBox="-50 -50 100 100" className={className} fill="none" stroke="currentColor" strokeWidth="2">
      {[46, 38, 30, 22].map((r) => <circle key={r} r={r} strokeDasharray={r === 38 ? "2 3" : undefined} />)}
      {rays.map((a) => <path key={a} d="M0 -8 L4 -20 L-4 -20 Z" transform={`rotate(${a})`} fill="currentColor" stroke="none" />)}
      <circle r="6" fill="currentColor" stroke="none" />
    </svg>
  )
}

export function App() {
  const [api_ok, setOk] = useState<boolean | null>(null)
  const [tab, setTab] = useState("chat")
  useEffect(() => { api("/api/health").then(() => setOk(true)).catch(() => setOk(false)) }, [])
  const cur = NAV.findIndex((n) => n.v === tab)

  const trigger =
    "justify-start gap-3 rounded-sm px-3 py-2.5 text-sm font-medium uppercase tracking-wide text-sidebar-foreground/80 hover:text-sidebar-foreground! data-active:bg-sidebar-foreground! data-active:text-sidebar! after:hidden"
  return (
    <Tabs value={tab} onValueChange={(v) => setTab(String(v))} orientation="vertical" className="mx-auto min-h-svh max-w-[1500px] flex-col gap-0 md:flex-row">
      <aside className="relative flex shrink-0 flex-col gap-6 overflow-hidden bg-sidebar px-4 py-6 text-sidebar-foreground md:sticky md:top-0 md:h-svh md:w-72">
        <Drum className="pointer-events-none absolute -right-16 -bottom-16 size-64 text-sidebar-foreground/10" />
        <div className="relative flex items-center gap-3">
          <Drum className="size-11 shrink-0" />
          <div className="leading-tight">
            <div className="font-heading text-2xl tracking-wide uppercase">PTIT-DIA-AGENT</div>
            <div className="text-xs text-sidebar-foreground/75">Hệ đa agent hỗ trợ tư vấn đái tháo đường</div>
          </div>
        </div>
        <div className="relative h-px bg-sidebar-foreground/30" />
        <TabsList className="relative w-full gap-1 bg-transparent p-0">
          {NAV.map((n) => (
            <TabsTrigger key={n.v} value={n.v} className={trigger}>
              {n.title}
            </TabsTrigger>
          ))}
        </TabsList>
        <div className="relative mt-auto flex flex-col gap-3">
          {api_ok === false && <Badge variant="destructive">API lỗi</Badge>}
        </div>
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="dongson-band" aria-hidden />
        <header className="flex items-end gap-4 px-4 pt-6 md:px-8">
          <div className="pb-1">
            <h1 className="text-4xl leading-none text-primary md:text-5xl">{NAV[cur].title}</h1>
            <p className="mt-1 text-sm tracking-wide text-muted-foreground uppercase">{NAV[cur].desc}</p>
          </div>
        </header>
        <main className="min-w-0 flex-1 p-4 md:px-8 md:py-6">
          <TabsContent value="chat"><ChatTab /></TabsContent>
          <TabsContent value="assess"><AssessTab /></TabsContent>
          <TabsContent value="forecast"><ForecastTab /></TabsContent>
          <TabsContent value="graph"><GraphTab /></TabsContent>
          <TabsContent value="models"><ModelsTab /></TabsContent>
        </main>
      </div>
    </Tabs>
  )
}

export default App
