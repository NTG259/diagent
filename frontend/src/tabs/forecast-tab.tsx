import { useState } from "react"
import { CartesianGrid, Line, LineChart, ReferenceLine, XAxis, YAxis } from "recharts"
import { TrendingUpIcon } from "lucide-react"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { ChartContainer, ChartLegend, ChartLegendContent, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart"
import { Field, FieldDescription, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { Spinner } from "@/components/ui/spinner"
import { Markdown } from "@/components/markdown"
import { api } from "@/lib/api"

const config = {
  measured: { label: "Đã đo", color: "var(--chart-1)" },
  forecast: { label: "Dự báo", color: "var(--chart-5)" },
} satisfies ChartConfig

export function ForecastTab() {
  const [text, setText] = useState("142, 168, 131, 155, 178, 149, 160, 183, 152, 171")
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState("")
  const [out, setOut] = useState<{ data: any[]; summary: string } | null>(null)

  async function run() {
    setBusy(true); setErr("")
    const readings = text.split(/[,;\s]+/).filter(Boolean).map(Number)
    try {
      const r = await api("/api/forecast", { readings, steps: 3 })
      const data = [
        ...readings.map((v, i) => ({ t: "#" + (i + 1), measured: v, forecast: i === readings.length - 1 ? v : null })),
        ...r.forecast.map((v: number, i: number) => ({ t: "Dự báo " + (i + 1), measured: null, forecast: v })),
      ]
      setOut({ data, summary: r.summary || `Dự báo: **${r.forecast.join(", ")}** mg/dL. ${r.note}` })
    } catch (e) { setErr((e as Error).message) }
    setBusy(false)
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Dự báo đường huyết lần đo tiếp theo (LSTM/GRU)</CardTitle>
        <CardDescription>Nhập ít nhất 8 lần đo gần nhất (mg/dL), cách nhau bởi dấu phẩy. Khoảng cách mặc định 6 giờ.</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        <Field>
          <FieldLabel htmlFor="readings">Các lần đo (mg/dL)</FieldLabel>
          <div className="flex gap-2">
            <Input id="readings" value={text} onChange={(e) => setText(e.target.value)} />
            <Button onClick={run} disabled={busy}>
              {busy ? <Spinner data-icon="inline-start" /> : <TrendingUpIcon data-icon="inline-start" />}Dự báo
            </Button>
          </div>
          <FieldDescription>Ngưỡng tham chiếu: 70 và 180 mg/dL.</FieldDescription>
        </Field>
        {err && <Alert variant="destructive"><AlertDescription>Lỗi: {err}</AlertDescription></Alert>}
        {out && (
          <>
            <ChartContainer config={config} className="h-72 w-full">
              <LineChart data={out.data} margin={{ left: 0, right: 8 }}>
                <CartesianGrid vertical={false} />
                <XAxis dataKey="t" tickLine={false} axisLine={false} />
                <YAxis width={36} tickLine={false} axisLine={false} domain={[40, "auto"]} />
                <ChartTooltip content={<ChartTooltipContent />} />
                <ChartLegend content={<ChartLegendContent />} />
                <ReferenceLine y={70} stroke="var(--chart-4)" strokeDasharray="3 3" />
                <ReferenceLine y={180} stroke="var(--chart-3)" strokeDasharray="3 3" />
                <Line dataKey="measured" stroke="var(--color-measured)" strokeWidth={2} dot connectNulls={false} />
                <Line dataKey="forecast" stroke="var(--color-forecast)" strokeWidth={2} strokeDasharray="6 4" dot />
              </LineChart>
            </ChartContainer>
            <Markdown text={out.summary} />
          </>
        )}
      </CardContent>
    </Card>
  )
}
