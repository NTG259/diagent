import { useCallback, useEffect, useRef, useState } from "react"
import { Network } from "vis-network"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Select, SelectContent, SelectGroup, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Badge } from "@/components/ui/badge"
import { api } from "@/lib/api"

const COLORS: Record<string, string> = {
  Disease: "#c0392b", Condition: "#e67e22", Symptom: "#f1c40f", RiskFactor: "#8e44ad", Test: "#2980b9",
  AcuteComplication: "#d35400", ChronicComplication: "#7f4f24", Intervention: "#27ae60", Drug: "#16a085", Guideline: "#34495e",
}

export function GraphTab() {
  const box = useRef<HTMLDivElement>(null)
  const net = useRef<Network | null>(null)
  const [entities, setEntities] = useState<string[]>([])
  const [entity, setEntity] = useState("Đái tháo đường")
  const [info, setInfo] = useState("")
  const [err, setErr] = useState("")

  const draw = useCallback(async (e: string | null) => {
    try {
      const g = await api("/api/graph" + (e ? "?entity=" + encodeURIComponent(e) : ""))
      setEntities(g.entities)
      if (g.center) setEntity(g.center)
      const dark = false
      const nodes = (g.nodes.map((n: any) => ({
        id: n.id, label: n.id, title: n.type, shape: "dot", size: n.id === g.center ? 26 : 15,
        color: COLORS[n.type] || "#999", font: { color: dark ? "#eee" : "#111", size: 15 },
      })))
      const edges = (g.edges.map((x: any) => ({
        from: x.from, to: x.to, label: x.rel, arrows: "to", font: { size: 10, align: "middle", color: dark ? "#bbb" : "#444" }, color: "#9bb",
      })))
      net.current?.destroy()
      if (box.current) net.current = new Network(box.current, { nodes, edges }, { physics: { stabilization: true, barnesHut: { springLength: 160 } } })
      setInfo(`${g.nodes.length} nút, ${g.edges.length} quan hệ`)
      setErr("")
    } catch (x) { setErr((x as Error).message) }
  }, [])

  useEffect(() => { draw("Đái tháo đường"); return () => net.current?.destroy() }, [draw])

  return (
    <Card>
      <CardHeader>
        <CardTitle>Đồ thị tri thức đái tháo đường</CardTitle>
        <CardDescription>Chọn một thực thể để xem các quan hệ lân cận, hoặc xem toàn bộ đồ thị.</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        <div className="flex flex-wrap items-center gap-2">
          <Select value={entity} onValueChange={(v) => v && setEntity(v)} items={entities.map((e) => ({ value: e, label: e }))}>
            <SelectTrigger className="w-64"><SelectValue /></SelectTrigger>
            <SelectContent><SelectGroup>{entities.map((e) => <SelectItem key={e} value={e}>{e}</SelectItem>)}</SelectGroup></SelectContent>
          </Select>
          <Button onClick={() => draw(entity)}>Xem lân cận</Button>
          <Button variant="outline" onClick={() => draw(null)}>Toàn bộ đồ thị</Button>
          {info && <Badge variant="secondary">{info}</Badge>}
          {err && <span className="text-sm text-destructive">Lỗi: {err}</span>}
        </div>
        <div ref={box} className="h-[560px] w-full rounded-lg border bg-card" />
        <div className="flex flex-wrap gap-3 text-xs text-muted-foreground">
          {Object.entries(COLORS).map(([k, c]) => (
            <span key={k} className="flex items-center gap-1.5"><span className="size-2.5 rounded-full" style={{ background: c }} />{k}</span>
          ))}
        </div>
      </CardContent>
    </Card>
  )
}
