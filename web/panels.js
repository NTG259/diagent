// Panels: risk assessment form, glucose monitoring/forecast, knowledge graph, model metrics.
const CDC_FIELDS = [
  ["AgeYears", "Tuổi", "num", 52], ["Sex", "Giới tính", ["0:Nữ", "1:Nam"], 1], ["BMI", "BMI (kg/m²)", "num", 29],
  ["GenHlth", "Sức khỏe tự đánh giá", ["1:Rất tốt", "2:Tốt", "3:Khá", "4:Trung bình", "5:Kém"], 3],
  ["MentHlth", "Số ngày tinh thần kém/30", "num", 2], ["PhysHlth", "Số ngày thể chất kém/30", "num", 3],
  ["Education", "Học vấn (1–6)", "num", 5], ["Income", "Thu nhập (1–8)", "num", 5],
  ["HighBP", "Tăng huyết áp", "chk", 1], ["HighChol", "Mỡ máu cao", "chk", 1], ["CholCheck", "Đã kiểm tra mỡ máu 5 năm qua", "chk", 1],
  ["Smoker", "Từng hút ≥100 điếu", "chk", 0], ["Stroke", "Từng đột quỵ", "chk", 0], ["HeartDiseaseorAttack", "Bệnh mạch vành/nhồi máu", "chk", 0],
  ["PhysActivity", "Có vận động 30 ngày qua", "chk", 0], ["Fruits", "Ăn trái cây mỗi ngày", "chk", 0], ["Veggies", "Ăn rau mỗi ngày", "chk", 1],
  ["HvyAlcoholConsump", "Uống nhiều rượu bia", "chk", 0], ["AnyHealthcare", "Có bảo hiểm y tế", "chk", 1], ["NoDocbcCost", "Không đi khám vì chi phí", "chk", 0],
  ["DiffWalk", "Khó khăn khi đi lại", "chk", 0],
];
const PIMA_FIELDS = [["Pregnancies", "Số lần mang thai", "num", 2], ["Glucose", "Glucose 2h OGTT (mg/dL)", "num", 148],
  ["BloodPressure", "HA tâm trương (mmHg)", "num", 72], ["SkinThickness", "Nếp gấp da (mm)", "num", 35], ["Insulin", "Insulin 2h (µU/mL)", "num", ""],
  ["BMI", "BMI", "num", 33.6], ["DiabetesPedigreeFunction", "Chỉ số tiền sử gia đình", "num", 0.627], ["Age", "Tuổi", "num", 50]];

function buildForm(el, fields) {
  el.innerHTML = fields.map(([k, label, t, v]) => {
    if (t === "chk") return `<label class="chk"><input type="checkbox" name="${k}" ${v ? "checked" : ""}>${label}</label>`;
    if (Array.isArray(t)) return `<label>${label}<select name="${k}">${t.map((o) => { const [val, txt] = o.split(":"); return `<option value="${val}" ${+val === v ? "selected" : ""}>${txt}</option>`; }).join("")}</select></label>`;
    return `<label>${label}<input name="${k}" type="number" step="any" value="${v}"></label>`;
  }).join("");
}
function readForm(el) {
  const out = {};
  el.querySelectorAll("input,select").forEach((i) => {
    if (i.type === "checkbox") out[i.name] = i.checked ? 1 : 0;
    else if (i.value !== "") out[i.name] = parseFloat(i.value);
  });
  return out;
}
buildForm($("#form-cdc"), CDC_FIELDS);
buildForm($("#form-pima"), PIMA_FIELDS);
document.querySelectorAll('input[name="kind"]').forEach((r) => r.addEventListener("change", () => {
  $("#form-cdc").classList.toggle("hidden", r.value !== "cdc" || !r.checked);
  $("#form-pima").classList.toggle("hidden", r.value !== "pima" || !r.checked);
}));

let planChart, fcChart, network;
$("#btn-assess").addEventListener("click", async () => {
  const kind = document.querySelector('input[name="kind"]:checked').value;
  const measurements = {};
  if ($("#m-fpg").value) measurements.glucose_fasting = +$("#m-fpg").value;
  if ($("#m-a1c").value) measurements.hba1c = +$("#m-a1c").value;
  $("#assess-out").innerHTML = '<span class="muted">Coordinator đang điều phối các agent…</span>';
  try {
    const r = await api("/api/assess", { kind, features: readForm($("#form-" + kind)), measurements });
    const p = r.prediction;
    $("#risk-gauge").innerHTML = `<div class="gauge"><b>${(p.probability * 100).toFixed(1)}%</b><div class="bar"><div class="mark" style="left:${p.probability * 100}%"></div></div><span>${p.risk_level}</span></div>`;
    $("#assess-out").innerHTML = md(r.answer) + `<p class="muted">request_id: <a href="/api/audit/${r.request_id}" target="_blank" rel="noopener">${r.request_id}</a></p>`;
    renderTrace($("#trace-assess"), r.trace);
    const s = r.plan.steps;
    planChart?.destroy();
    planChart = new Chart($("#plan-chart"), { type: "line", data: { labels: ["T0", ...s.map((x) => "T" + x.month)],
      datasets: [{ label: "Theo kế hoạch DQN", data: [r.plan.initial_state.hba1c, ...s.map((x) => x.sim_hba1c)], borderColor: "#1f6f4f", tension: .3 },
        { label: "Không can thiệp", data: [r.plan.initial_state.hba1c, ...r.plan.baseline_hba1c], borderColor: "#c0392b", borderDash: [6, 4], tension: .3 }] },
      options: { plugins: { title: { display: true, text: "Quỹ đạo HbA1c mô phỏng theo kế hoạch DQN" } } } });
  } catch (e) { $("#assess-out").textContent = "Lỗi: " + e.message; }
});

$("#btn-forecast").addEventListener("click", async () => {
  const readings = $("#readings").value.split(/[,;\s]+/).filter(Boolean).map(Number);
  try {
    const r = await api("/api/forecast", { readings, steps: 3 });
    const labels = [...readings.map((_, i) => "#" + (i + 1)), ...r.forecast.map((_, i) => "Dự báo " + (i + 1))];
    fcChart?.destroy();
    fcChart = new Chart($("#forecast-chart"), { type: "line", data: { labels, datasets: [
      { label: "Đã đo", data: readings, borderColor: "#1f6f4f" },
      { label: `Dự báo ${r.model}`, data: [...Array(readings.length - 1).fill(null), readings.at(-1), ...r.forecast], borderColor: "#c0392b", borderDash: [6, 4] },
      { label: "Ngưỡng 70", data: labels.map(() => 70), borderColor: "#f2c14e", pointRadius: 0 },
      { label: "Ngưỡng 180", data: labels.map(() => 180), borderColor: "#e0603f", pointRadius: 0 }] } });
    $("#forecast-out").innerHTML = md(r.summary || `Dự báo: **${r.forecast.join(", ")}** mg/dL. ${r.note}`);
  } catch (e) { $("#forecast-out").textContent = "Lỗi: " + e.message; }
});

const COLORS = { Disease: "#c0392b", Condition: "#e67e22", Symptom: "#f1c40f", RiskFactor: "#8e44ad", Test: "#2980b9",
  AcuteComplication: "#d35400", ChronicComplication: "#7f4f24", Intervention: "#27ae60", Drug: "#16a085", Guideline: "#34495e" };
async function drawGraph(entity) {
  const g = await api("/api/graph" + (entity ? "?entity=" + encodeURIComponent(entity) : ""));
  if (!$("#entity").options.length) $("#entity").innerHTML = g.entities.map((e) => `<option>${e}</option>`).join("");
  if (g.center) $("#entity").value = g.center;
  const nodes = new vis.DataSet(g.nodes.map((n) => ({ id: n.id, label: n.id, color: COLORS[n.type] || "#999", font: { color: "#111", size: 15 }, shape: "dot", size: n.id === g.center ? 26 : 15, title: n.type })));
  const edges = new vis.DataSet(g.edges.map((e) => ({ from: e.from, to: e.to, label: e.rel, arrows: "to", font: { size: 10, align: "middle" }, color: "#9bb" })));
  network?.destroy();
  network = new vis.Network($("#network"), { nodes, edges }, { physics: { stabilization: true, barnesHut: { springLength: 160 } } });
  $("#graph-info").textContent = `${g.nodes.length} nút, ${g.edges.length} quan hệ`;
}
$("#btn-graph").addEventListener("click", () => drawGraph($("#entity").value));
$("#btn-graph-all").addEventListener("click", () => drawGraph(null));

async function loadMetrics() {
  const m = await api("/api/metrics");
  const row = (name, t) => `<tr><td>${name}</td><td>${t.accuracy}</td><td>${t.precision}</td><td>${t.recall}</td><td>${t.f1}</td><td>${t.roc_auc}</td></tr>`;
  let html = "";
  for (const ds of ["cdc", "pima"]) {
    const r = m["classifier_" + ds]; if (!r) continue;
    html += `<h3>Phân loại ${ds.toUpperCase()} – ${r.n_rows.toLocaleString()} dòng, mô hình triển khai: ${r.selected_deep_model.toUpperCase()}</h3>
      <table class="m"><tr><th>Mô hình</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th></tr>
      ${Object.entries(r.models).map(([k, v]) => row(k, v.test)).join("")}</table>`;
  }
  const gf = m.glucose_forecaster;
  if (gf) html += `<h3>Dự báo đường huyết (MAE/RMSE mg/dL trên bệnh nhân test)</h3><table class="m"><tr><th>Mô hình</th><th>MAE</th><th>RMSE</th></tr>${Object.entries(gf.models).map(([k, v]) => `<tr><td>${k}</td><td>${v.test.mae}</td><td>${v.test.rmse}</td></tr>`).join("")}</table>`;
  const rl = m.rl_dqn;
  if (rl) html += `<h3>Học tăng cường – 500 episode đánh giá</h3><table class="m"><tr><th>Chính sách</th><th>Thưởng TB</th><th>HbA1c cuối</th><th>% HbA1c &lt; 7</th></tr>${["dqn_best", "heuristic", "random"].map((k) => `<tr><td>${k}</td><td>${rl.results[k].mean_reward}</td><td>${rl.results[k].final_hba1c}</td><td>${(rl.results[k].pct_hba1c_below_7 * 100).toFixed(1)}%</td></tr>`).join("")}</table>`;
  $("#metrics").innerHTML = html;
}
window.addEventListener("tab", (e) => { if (e.detail === "graph" && !network) drawGraph("Đái tháo đường"); if (e.detail === "models") loadMetrics(); });
