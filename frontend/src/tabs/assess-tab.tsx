import { useState } from "react"
import { Line, LineChart, CartesianGrid, XAxis, YAxis } from "recharts"
import { ActivityIcon } from "lucide-react"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { ChartContainer, ChartLegend, ChartLegendContent, ChartTooltip, ChartTooltipContent, type ChartConfig } from "@/components/ui/chart"
import { Checkbox } from "@/components/ui/checkbox"
import { Field, FieldGroup, FieldLabel, FieldLegend, FieldSet } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { Select, SelectContent, SelectGroup, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Separator } from "@/components/ui/separator"
import { Spinner } from "@/components/ui/spinner"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { Markdown } from "@/components/markdown"
import { TraceList } from "@/components/trace-list"
import { api, type TraceItem } from "@/lib/api"

type FieldDef =
  | { k: string; label: string; t: "num"; v: number | "" }
  | { k: string; label: string; t: "chk"; v: 0 | 1 }
  | { k: string; label: string; t: "sel"; v: number; opts: [string, string][] }

const CDC: FieldDef[] = [
  { k: "AgeYears", label: "Tuổi", t: "num", v: 52 },
  { k: "Sex", label: "Giới tính", t: "sel", v: 1, opts: [["0", "Nữ"], ["1", "Nam"]] },
  { k: "BMI", label: "BMI (kg/m²)", t: "num", v: 29 },
  { k: "GenHlth", label: "Sức khỏe tự đánh giá", t: "sel", v: 3, opts: [["1", "Rất tốt"], ["2", "Tốt"], ["3", "Khá"], ["4", "Trung bình"], ["5", "Kém"]] },
  { k: "MentHlth", label: "Số ngày tinh thần kém/30", t: "num", v: 2 },
  { k: "PhysHlth", label: "Số ngày thể chất kém/30", t: "num", v: 3 },
  { k: "Education", label: "Học vấn (1–6)", t: "num", v: 5 },
  { k: "Income", label: "Thu nhập (1–8)", t: "num", v: 5 },
  { k: "HighBP", label: "Tăng huyết áp", t: "chk", v: 1 },
  { k: "HighChol", label: "Mỡ máu cao", t: "chk", v: 1 },
  { k: "CholCheck", label: "Đã kiểm tra mỡ máu 5 năm qua", t: "chk", v: 1 },
  { k: "Smoker", label: "Từng hút ≥100 điếu", t: "chk", v: 0 },
  { k: "Stroke", label: "Từng đột quỵ", t: "chk", v: 0 },
  { k: "HeartDiseaseorAttack", label: "Bệnh mạch vành/nhồi máu", t: "chk", v: 0 },
  { k: "PhysActivity", label: "Có vận động 30 ngày qua", t: "chk", v: 0 },
  { k: "Fruits", label: "Ăn trái cây mỗi ngày", t: "chk", v: 0 },
  { k: "Veggies", label: "Ăn rau mỗi ngày", t: "chk", v: 1 },
  { k: "HvyAlcoholConsump", label: "Uống nhiều rượu bia", t: "chk", v: 0 },
  { k: "AnyHealthcare", label: "Có bảo hiểm y tế", t: "chk", v: 1 },
  { k: "NoDocbcCost", label: "Không đi khám vì chi phí", t: "chk", v: 0 },
  { k: "DiffWalk", label: "Khó khăn khi đi lại", t: "chk", v: 0 },
]
const PIMA: FieldDef[] = [
  { k: "Pregnancies", label: "Số lần mang thai", t: "num", v: 2 },
  { k: "Glucose", label: "Glucose 2h OGTT (mg/dL)", t: "num", v: 148 },
  { k: "BloodPressure", label: "HA tâm trương (mmHg)", t: "num", v: 72 },
  { k: "SkinThickness", label: "Nếp gấp da (mm)", t: "num", v: 35 },
  { k: "Insulin", label: "Insulin 2h (µU/mL)", t: "num", v: "" },
  { k: "BMI", label: "BMI", t: "num", v: 33.6 },
  { k: "DiabetesPedigreeFunction", label: "Chỉ số tiền sử gia đình", t: "num", v: 0.627 },
  { k: "Age", label: "Tuổi", t: "num", v: 50 },
]

const chartConfig = {
  dqn: { label: "Theo kế hoạch DQN", color: "var(--chart-1)" },
  base: { label: "Không can thiệp", color: "var(--chart-5)" },
} satisfies ChartConfig

type Kind = "cdc" | "pima"
type Values = Record<string, string | number | boolean>
const init = (defs: FieldDef[]): Values => Object.fromEntries(defs.map((d) => [d.k, d.t === "chk" ? d.v === 1 : d.v]))

function toPayload(defs: FieldDef[], vals: Values) {
  const out: Record<string, number> = {}
  for (const d of defs) {
    const v = vals[d.k]
    if (d.t === "chk") out[d.k] = v ? 1 : 0
    else if (v !== "" && v !== undefined) out[d.k] = Number(v)
  }
  return out
}

export function AssessTab() {
  const [kind, setKind] = useState<Kind>("cdc")
  const [vals, setVals] = useState<Record<Kind, Values>>({ cdc: init(CDC), pima: init(PIMA) })
  const [fpg, setFpg] = useState("")
  const [a1c, setA1c] = useState("")
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState("")
  const [res, setRes] = useState<any>(null)
  const defs = kind === "cdc" ? CDC : PIMA
  const set = (k: string, v: string | number | boolean) => setVals((s) => ({ ...s, [kind]: { ...s[kind], [k]: v } }))

  async function run() {
    setBusy(true); setErr("")
    const measurements: Record<string, number> = {}
    if (fpg) measurements.glucose_fasting = +fpg
    if (a1c) measurements.hba1c = +a1c
    try { setRes(await api("/api/assess", { kind, features: toPayload(defs, vals[kind]), measurements })) }
    catch (e) { setErr((e as Error).message) }
    setBusy(false)
  }

  const p = res?.prediction
  const pct = p ? p.probability * 100 : 0
  const plan = res?.plan
  const planData = plan
    ? [{ t: "T0", dqn: plan.initial_state.hba1c, base: plan.initial_state.hba1c },
       ...plan.steps.map((s: any, i: number) => ({ t: "T" + s.month, dqn: s.sim_hba1c, base: plan.baseline_hba1c[i] }))]
    : []

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card>
        <CardHeader>
          <CardTitle>Đánh giá nguy cơ (đa agent)</CardTitle>
          <CardDescription>Chọn bộ dữ liệu, nhập hồ sơ rồi để Coordinator điều phối các agent.</CardDescription>
        </CardHeader>
        <CardContent className="flex flex-col gap-5">
          <ToggleGroup value={[kind]} onValueChange={(v) => v[0] && setKind(v[0] as Kind)} variant="outline">
            <ToggleGroupItem value="cdc">Lối sống (CDC BRFSS)</ToggleGroupItem>
            <ToggleGroupItem value="pima">Chỉ số lâm sàng (Pima)</ToggleGroupItem>
          </ToggleGroup>

          <FieldGroup className="grid gap-4 sm:grid-cols-2">
            {defs.filter((d) => d.t !== "chk").map((d) => (
              <Field key={d.k}>
                <FieldLabel htmlFor={`${kind}-${d.k}`}>{d.label}</FieldLabel>
                {d.t === "sel" ? (
                  <Select value={String(vals[kind][d.k])} onValueChange={(v) => set(d.k, Number(v))}
                    items={d.opts.map(([value, label]) => ({ value, label }))}>
                    <SelectTrigger id={`${kind}-${d.k}`} className="w-full"><SelectValue /></SelectTrigger>
                    <SelectContent><SelectGroup>
                      {d.opts.map(([value, label]) => <SelectItem key={value} value={value}>{label}</SelectItem>)}
                    </SelectGroup></SelectContent>
                  </Select>
                ) : (
                  <Input id={`${kind}-${d.k}`} type="number" step="any" value={String(vals[kind][d.k])} onChange={(e) => set(d.k, e.target.value)} />
                )}
              </Field>
            ))}
          </FieldGroup>

          {kind === "cdc" && (
            <FieldSet>
              <FieldLegend variant="label">Yếu tố nguy cơ & lối sống</FieldLegend>
              <FieldGroup className="grid gap-3 sm:grid-cols-2">
                {defs.filter((d) => d.t === "chk").map((d) => (
                  <Field key={d.k} orientation="horizontal">
                    <Checkbox id={`c-${d.k}`} checked={!!vals.cdc[d.k]} onCheckedChange={(c) => set(d.k, !!c)} />
                    <FieldLabel htmlFor={`c-${d.k}`} className="font-normal">{d.label}</FieldLabel>
                  </Field>
                ))}
              </FieldGroup>
            </FieldSet>
          )}

          <Separator />
          <FieldSet>
            <FieldLegend variant="label">Xét nghiệm (không bắt buộc)</FieldLegend>
            <FieldGroup className="grid gap-4 sm:grid-cols-2">
              <Field><FieldLabel htmlFor="m-fpg">Glucose lúc đói (mg/dL)</FieldLabel><Input id="m-fpg" type="number" value={fpg} onChange={(e) => setFpg(e.target.value)} /></Field>
              <Field><FieldLabel htmlFor="m-a1c">HbA1c (%)</FieldLabel><Input id="m-a1c" type="number" step="0.1" value={a1c} onChange={(e) => setA1c(e.target.value)} /></Field>
            </FieldGroup>
          </FieldSet>
          <Button onClick={run} disabled={busy}>
            {busy ? <Spinner data-icon="inline-start" /> : <ActivityIcon data-icon="inline-start" />}
            Phân tích bằng hệ đa agent
          </Button>
        </CardContent>
      </Card>

      <Card>
        <CardHeader><CardTitle>Kết quả</CardTitle></CardHeader>
        <CardContent className="flex flex-col gap-4">
          {err && <Alert variant="destructive"><AlertDescription>Lỗi: {err}</AlertDescription></Alert>}
          {!res && !err && <p className="text-sm text-muted-foreground">Chưa có kết quả.</p>}
          {p && (
            <>
              <div className="flex flex-col gap-2">
                <div className="flex items-baseline gap-3">
                  <span className="text-3xl font-semibold tabular-nums">{pct.toFixed(1)}%</span>
                  <Badge variant={pct >= 50 ? "destructive" : "secondary"}>{p.risk_level}</Badge>
                </div>
                <div className="relative h-2 rounded-full bg-muted">
                  <div className="absolute inset-y-0 left-0 rounded-full bg-primary" style={{ width: `${Math.min(100, pct)}%` }} />
                </div>
              </div>
              <Markdown text={res.answer} />
              <p className="text-xs text-muted-foreground">
                request_id: <a className="underline" href={`/api/audit/${res.request_id}`} target="_blank" rel="noopener noreferrer">{res.request_id}</a>
              </p>
              <Separator />
              <div>
                <h3 className="mb-2 text-sm font-medium">Quỹ đạo HbA1c mô phỏng theo kế hoạch DQN</h3>
                <ChartContainer config={chartConfig} className="h-52 w-full">
                  <LineChart data={planData} margin={{ left: 0, right: 8 }}>
                    <CartesianGrid vertical={false} />
                    <XAxis dataKey="t" tickLine={false} axisLine={false} />
                    <YAxis width={32} tickLine={false} axisLine={false} domain={["auto", "auto"]} />
                    <ChartTooltip content={<ChartTooltipContent />} />
                    <ChartLegend content={<ChartLegendContent />} />
                    <Line dataKey="dqn" stroke="var(--color-dqn)" strokeWidth={2} dot={false} type="monotone" />
                    <Line dataKey="base" stroke="var(--color-base)" strokeWidth={2} strokeDasharray="6 4" dot={false} type="monotone" />
                  </LineChart>
                </ChartContainer>
              </div>
              <Separator />
              <div><h3 className="mb-2 text-sm font-medium">Trace</h3><TraceList trace={res.trace as TraceItem[]} /></div>
            </>
          )}
        </CardContent>
      </Card>
    </div>
  )
}
