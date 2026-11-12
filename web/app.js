// Core UI: tabs, health badge, chat with the Coordinator, trace & sources rendering.
const $ = (s) => document.querySelector(s);
const api = async (path, body) => {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const data = await r.json();
  if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : data.detail?.errors ? data.detail.errors.join("; ") : JSON.stringify(data.detail));
  return data;
};

// Minimal, safe markdown: escape HTML first, then **bold**, _italic_, "- " bullets, [n] citations
function md(text) {
  const esc = text.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
  return esc.split(/\n\n+/).map((block) => {
    const lines = block.split("\n");
    const fmt = (s) => s.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/(^|\s)_(.+?)_(?=\s|$)/g, "$1<i>$2</i>")
      .replace(/\[(\d+)\]/g, '<sup class="cite">[$1]</sup>');
    if (lines.every((l) => l.startsWith("- ") || !l.trim()))
      return "<ul>" + lines.filter((l) => l.trim()).map((l) => `<li>${fmt(l.slice(2))}</li>`).join("") + "</ul>";
    if (lines.length > 1 && lines.slice(1).every((l) => l.startsWith("- ")))
      return `<p>${fmt(lines[0])}</p><ul>` + lines.slice(1).map((l) => `<li>${fmt(l.slice(2))}</li>`).join("") + "</ul>";
    return `<p>${fmt(block)}</p>`;
  }).join("");
}

function renderTrace(el, trace) {
  el.innerHTML = (trace || []).map((t) => `<li><b>${t.agent}</b>: ${t.action} <span>(${t.ms} ms)</span></li>`).join("");
}
function renderSources(el, sources) {
  el.innerHTML = (sources || []).map((s) => `<li><a href="${s.url}" target="_blank" rel="noopener">${s.title}</a><br><span class="muted">${s.source} · sim=${s.score}</span></li>`).join("") || '<li class="muted">Không có</li>';
}

// Tabs
document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.id === "tab-" + b.dataset.tab));
  window.dispatchEvent(new CustomEvent("tab", { detail: b.dataset.tab }));
}));

api("/api/health").then((h) => { const el = $("#health"); el.textContent = `KG: ${h.graph_backend} · LLM: ${h.llm}`; el.classList.add("ok"); })
  .catch(() => ($("#health").textContent = "API lỗi"));

// Chat
const history = [];
function addMsg(role, html, cls = "") {
  const d = document.createElement("div");
  d.className = `msg ${role} ${cls}`;
  d.innerHTML = html;
  $("#messages").appendChild(d);
  $("#messages").scrollTop = 1e9;
  return d;
}
async function ask(q) {
  addMsg("user", md(q));
  const wait = addMsg("bot", '<span class="muted">Các agent đang xử lý…</span>');
  try {
    const r = await api("/api/chat", { question: q, history: history.slice(-10) });
    const blocked = r.trace.some((t) => t.agent === "Rule Agent" && t.action.startsWith("chặn"));
    wait.className = "msg bot" + (blocked ? " blocked" : "");
    wait.innerHTML = md(r.answer);
    renderTrace($("#trace"), r.trace);
    renderSources($("#sources"), r.sources);
    history.push({ role: "user", content: q }, { role: "assistant", content: r.answer.slice(0, 1500) });
  } catch (e) { wait.innerHTML = "Lỗi: " + e.message; }
}
$("#chat-form").addEventListener("submit", (e) => { e.preventDefault(); const q = $("#q").value.trim(); if (q.length > 1) { $("#q").value = ""; ask(q); } });
document.querySelectorAll(".suggest button").forEach((b) => b.addEventListener("click", () => ask(b.textContent)));
addMsg("bot", md("Xin chào! Tôi là **DiaAgent**. Câu hỏi của bạn sẽ đi qua Rule Agent → Knowledge Agent (Neo4j + RAG) → Explanation Agent → Audit Agent. Hãy thử một câu hỏi gợi ý bên dưới."));
