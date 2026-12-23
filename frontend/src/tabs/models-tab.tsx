import { useEffect, useState } from "react"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { api } from "@/lib/api"

function Block({ title, head, rows }: { title: string; head: string[]; rows: (string | number)[][] }) {
  return (
    <Card>
      <CardHeader><CardTitle className="text-base">{title}</CardTitle></CardHeader>
      <CardContent>
        <Table>
          <TableHeader><TableRow>{head.map((h) => <TableHead key={h}>{h}</TableHead>)}</TableRow></TableHeader>
          <TableBody>
            {rows.map((r, i) => (
              <TableRow key={i}>{r.map((c, j) => <TableCell key={j} className={j ? "tabular-nums" : "font-medium"}>{c}</TableCell>)}</TableRow>
            ))}
          </TableBody>
        </Table>
      </CardContent>
    </Card>
  )
}

export function ModelsTab() {
  const [m, setM] = useState<any>(null)
  const [err, setErr] = useState("")
  useEffect(() => { api("/api/metrics").then(setM).catch((e) => setErr(e.message)) }, [])
  if (err) return <Alert variant="destructive"><AlertDescription>Lỗi: {err}</AlertDescription></Alert>
  if (!m) return <div className="flex flex-col gap-3"><Skeleton className="h-40" /><Skeleton className="h-40" /></div>

  const blocks = []
  for (const ds of ["cdc", "pima"]) {
    const r = m["classifier_" + ds]
    if (!r) continue
    blocks.push(
      <Block key={ds} title={`Phân loại ${ds.toUpperCase()} – ${r.n_rows.toLocaleString()} dòng, mô hình triển khai: ${r.selected_deep_model.toUpperCase()}`}
        head={["Mô hình", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]}
        rows={Object.entries<any>(r.models).map(([k, v]) => [k, v.test.accuracy, v.test.precision, v.test.recall, v.test.f1, v.test.roc_auc])} />
    )
  }
  const gf = m.glucose_forecaster
  if (gf) blocks.push(<Block key="gf" title="Dự báo đường huyết (MAE/RMSE mg/dL trên bệnh nhân test)" head={["Mô hình", "MAE", "RMSE"]}
    rows={Object.entries<any>(gf.models).map(([k, v]) => [k, v.test.mae, v.test.rmse])} />)
  const rl = m.rl_dqn
  if (rl) blocks.push(<Block key="rl" title="Học tăng cường – 500 episode đánh giá" head={["Chính sách", "Thưởng TB", "HbA1c cuối", "% HbA1c < 7"]}
    rows={["dqn_best", "heuristic", "random"].map((k) => [k, rl.results[k].mean_reward, rl.results[k].final_hba1c, (rl.results[k].pct_hba1c_below_7 * 100).toFixed(1) + "%"])} />)
  return <div className="flex flex-col gap-4">{blocks}</div>
}
