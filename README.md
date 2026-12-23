# DiaAgent – Hệ đa agent hỗ trợ tư vấn bệnh đái tháo đường

> Đồ án môn **Phát triển các hệ thống thông minh** – Học viện Công nghệ Bưu chính Viễn thông (PTIT).
> Kết hợp **Deep Learning** (phân loại nguy cơ, dự báo đường huyết), **Knowledge Graph Neo4j + RAG**,
> **luật an toàn/lâm sàng** và **Reinforcement Learning (DQN)**, điều phối bởi một Coordinator viết bằng **LangGraph**.

⚠️ **Nguyên mẫu học thuật – không phải thiết bị y tế.** Kết quả chỉ phục vụ giáo dục sức khỏe, không dùng để chẩn đoán, kê đơn hay điều chỉnh thuốc.

![Kiến trúc tổng quan](docs/images/architecture.png)

## Mục lục

- [Tính năng](#tính-năng)
- [Kiến trúc](#kiến-trúc)
- [Kết quả](#kết-quả)
- [Cài đặt và chạy](#cài-đặt-và-chạy)
- [API](#api)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Dữ liệu](#dữ-liệu)
- [Kiểm thử và đánh giá](#kiểm-thử-và-đánh-giá)
- [Quy trình Git](#quy-trình-git)
- [Giới hạn](#giới-hạn)

## Tính năng

| Tab | Mô tả | Agent tham gia |
|---|---|---|
| **Tư vấn** | Hỏi đáp tiếng Việt có trích dẫn nguồn, hiển thị trace; câu chat chứa hồ sơ sức khỏe tự chuyển sang đánh giá nguy cơ | Coordinator → Rule → Knowledge → Explanation |
| **Đánh giá nguy cơ** | Biểu mẫu lối sống (CDC) hoặc lâm sàng (Pima) → xác suất, yếu tố đóng góp, what-if, cờ luật, kế hoạch 6 tháng | + Prediction, Feature Attribution, Recommendation |
| **Dự báo đường huyết** | Thống kê TIR/CV/xu hướng, dự báo LSTM 3 lần đo tiếp theo, cảnh báo | Glucose Monitoring → Prediction → Rule |
| **Đồ thị tri thức** | Vẽ đồ thị Neo4j quanh một thực thể (vis-network) | Knowledge |
| **Mô hình** | Bảng kết quả đánh giá đọc từ `artifacts/reports` | – |

| Hỏi đáp có trích dẫn | Chặn yêu cầu nguy hiểm |
|---|---|
| ![Chat](docs/images/ui-chat.png) | ![Safety](docs/images/ui-safety-block.png) |

| Đánh giá nguy cơ đa agent | Đồ thị tri thức |
|---|---|
| ![Assess](docs/images/ui-risk-assessment.png) | ![Graph](docs/images/ui-knowledge-graph.png) |

## Kiến trúc

Hệ đa agent lai (hybrid MAS) gồm 6 tầng: UI → API + xử lý dữ liệu → điều phối → agent → tri thức + mô hình → đánh giá + kiểm toán.
Mọi agent trao đổi thông điệp `m = (request_id, agent, status, payload_summary, evidence, version, ms)`; kết quả không chắc chắn
hoặc mâu thuẫn được gắn cờ **cần chuyên gia y tế xem xét**.

| Agent | Kỹ thuật | Vai trò |
|---|---|---|
| **Coordinator** | LangGraph `StateGraph` | Xác định ý định, trích hồ sơ từ chat, định tuyến có điều kiện, dừng pipeline khi dữ liệu lỗi |
| **Patient Data Agent** | Quy tắc kiểm tra | Kiểm tra bắt buộc/khoảng giá trị/cờ 0-1/mức phân loại; tính BMI từ chiều cao-cân nặng; đổi mmol/L → mg/dL; Pima 0 → thiếu. Lỗi → HTTP 422 |
| **Rule Agent** | Regex + ngưỡng ADA 2025 | (1) Trước truy hồi: chặn prompt injection, dữ liệu định danh, hỏi liều thuốc, cờ cấp cứu. (2) Sau dự đoán: cờ ngưỡng glucose/HbA1c/BMI/huyết áp và **cờ mâu thuẫn** (mô hình thấp nhưng xét nghiệm ≥ ngưỡng chẩn đoán, mô hình cao nhưng xét nghiệm bình thường, sát ngưỡng ±0,05, thiếu nhiều chỉ số) |
| **Prediction Agent** | MLP, CNN-1D, LSTM (PyTorch) | Phân loại nguy cơ (CDC/Pima); dự báo đường huyết |
| **Feature Attribution Agent** | Occlusion, what-if | Yếu tố đóng góp vào điểm nguy cơ; mô phỏng thay đổi lối sống |
| **Knowledge Agent** | Neo4j KG + TF-IDF (GraphRAG) | Liên kết thực thể, quan hệ lân cận, truy hồi tài liệu thủ công + chunk web/PDF, cổng miền |
| **Recommendation Agent** | Deep Q-Network + action mask | Kế hoạch can thiệp 6 tháng (chỉ mô phỏng), so sánh với "không can thiệp" |
| **Explanation Agent** | Báo cáo có cấu trúc (+ LLM tùy chọn) | Báo cáo hỗ trợ quyết định: `prediction / rule_results / evidence / plan / limitations / human_review` + câu trả lời tiếng Việt có trích dẫn [n]; nguồn web/PDF được gắn nhãn "chưa kiểm duyệt" kèm URL |
| **Audit Agent** | JSONL | `request_id` (uuid4), thông điệp từng agent, phiên bản mô hình (sha256 rút gọn + kiến trúc + ngưỡng), lỗi, cờ; ghi `artifacts/audit/<ngày>.jsonl` |
| **Glucose Monitoring Agent** | Thống kê + LSTM | Phân tích nhật ký đường huyết |

<p align="center"><img src="docs/images/coordinator-langgraph.png" width="360" alt="LangGraph flow"></p>

- `chat`: intake → rules → (blocked | greeting | knowledge → explanation) → audit
- `assess`: intake → rules (an toàn văn bản) → patient data → prediction → rules (lâm sàng/mâu thuẫn) → feature attribution → knowledge → recommendation → explanation → audit
- Dữ liệu không hợp lệ: patient data → audit, `/api/assess` trả 422 kèm `request_id`.
- (Ảnh sơ đồ LangGraph ở trên là bản trước khi thêm Patient Data/Audit Agent.)

### Nguồn tri thức

- **Thủ công** (`knowledge/documents.json`, 16 tóm tắt, `source_type: manual`, đã kiểm duyệt).
- **Web + PDF** (`knowledge/web_sources.json`, `knowledge/pdf_sources.json`): `python -m ml.ingest_knowledge` tải trang
  công khai (tiếng Việt: Vinmec, Medlatec, Bạch Mai; tiếng Anh: CDC, NIDDK) và PDF hướng dẫn, tôn trọng `robots.txt`,
  User-Agent `DiaAgent-edu-crawler`, trễ 1–2 s, chỉ HTTPS, chỉ theo chuyển hướng cùng host, giới hạn dung lượng. Văn bản được làm sạch,
  cắt chunk ~800–1200 ký tự theo đoạn, loại trùng theo hash, lưu vào `<DATA_DIR>/../kb/chunks.jsonl`
  (**ngoài repo**, không commit vì bản quyền), `reviewed: false`. Chạy lại là idempotent; nguồn lỗi giữ nguyên dữ liệu cũ.
  File gốc (HTML/PDF đúng như tải về) được lưu ở `<DATA_DIR>/../kb/raw/<site>/<hash>-<slug>.html|.pdf`, kèm
  `raw/manifest.json` (URL, URL cuối, kích thước, SHA-256, thời điểm tải) để đối chiếu chunk với bản gốc theo `url`.
  `--raw-only` chỉ tải lại file gốc (không đụng `chunks.jsonl`), `--no-raw` bỏ qua việc lưu file gốc.
  Đặt `USE_WEB_CHUNKS=0` để chỉ dùng tài liệu thủ công. Nạp Neo4j (`ml.build_knowledge_graph`) sẽ thêm `(:Chunk)-[:MENTIONS]->(:Entity)` nếu có chunk.
- Một số site (Long Châu, Tâm Anh, WHO) trả HTTP 403 cho crawler lịch sự nên không có trong danh sách; các PDF WHO iris trả trang HTML.

## Kết quả

Số liệu sinh tự động bởi các script trong `ml/` (xem `artifacts/reports/*.json`).

| Thành phần | Thước đo (tập test) | Kết quả | Baseline |
|---|---|---|---|
| Phân loại CDC BRFSS (38.052 mẫu) – MLP | ROC-AUC / F1 | **0,829** / 0,468 | Logistic Regression 0,822 / 0,455 |
| Phân loại Pima (116 mẫu) – MLP | ROC-AUC / F1 | **0,866** / 0,736 | Logistic Regression 0,861 / 0,707 |
| Dự báo đường huyết (11 bệnh nhân test) – LSTM | MAE (mg/dL) | **61,1** | Persistence 80,9 · trung bình cửa sổ 62,1 |
| Recommendation DQN (500 episode) | % HbA1c < 7% | **48,0%** | Heuristic 28,6% · ngẫu nhiên 15,4% |
| GraphRAG (26 câu có nhãn) | Recall@1 / MRR | **0,846** / 0,888 | TF-IDF thuần 0,692 / 0,758 |
| Cổng miền (6 câu ngoài phạm vi) | Tỉ lệ từ chối | 6/6 (16 tài liệu thủ công) | – |
| Thêm 371 chunk web/PDF (nhãn chỉ trỏ tới tài liệu thủ công) | Recall@1 / Recall@3 / MRR GraphRAG | 0,269 / 0,577 / 0,428 | thủ công thuần 0,846 / 0,923 / 0,888 |
| Như trên, không phụ thuộc nguồn | Top-1 đúng chủ đề (thực thể KG) | 0,885 | thủ công thuần 0,885 |
| Như trên, cổng miền | Từ chối ngoài phạm vi / trả lời trong phạm vi | 6/6 / 25/26 (ngưỡng 0,20; ngưỡng 0,15 chỉ 4/6) | – |
| Rule Agent (18 câu có nhãn) | Độ chính xác | 18/18 | – |

## Cài đặt và chạy

Yêu cầu: Python ≥ 3.12, (tùy chọn) Docker Desktop cho Neo4j.

```bash
git clone https://github.com/NTG259/diagent.git && cd diagent
python -m venv .venv
.venv\Scripts\activate                      # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env                        # chỉnh mật khẩu Neo4j / khóa LLM nếu cần
```

**Chạy nhanh** (mô hình đã huấn luyện có sẵn trong `artifacts/`, đồ thị tự dùng bản trong bộ nhớ nếu không có Neo4j):

```bash
uvicorn app.main:app --port 8000            # http://localhost:8000 · tài liệu API: /docs
```

**Đầy đủ với Neo4j:**

```bash
docker compose up -d neo4j
python -m ml.build_knowledge_graph          # nạp 60 node, 113 quan hệ
uvicorn app.main:app --port 8000
```

**Nạp đồ thị bằng file Cypher (không cần Python):** `knowledge/DB_diabet.cypher` được sinh từ JSON bằng
`python -m ml.export_cypher`; dán vào Neo4j Browser (http://localhost:7474) hoặc chạy:

```bash
docker exec -i dia_agent-neo4j-1 cypher-shell -u neo4j -p <mật-khẩu> < knowledge/DB_diabet.cypher
```

File dùng `MERGE` + ràng buộc duy nhất nên chạy lại không tạo trùng; cuối file có 5 truy vấn mẫu.

**Huấn luyện lại** (cần dữ liệu ở `../data/raw`, xem [Dữ liệu](#dữ-liệu)):

```bash
python -m ml.train_classifiers              # MLP / CNN-1D / Logistic Regression
python -m ml.train_glucose_forecaster       # RNN / LSTM / GRU
python -m ml.train_rl_agent                 # DQN, 3 seed
python -m ml.ingest_knowledge               # tải web + PDF -> chunks.jsonl + raw/ (file gốc), ngoài repo
python -m ml.ingest_knowledge --raw-only    # chỉ tải file gốc HTML/PDF vào kb/raw/
python -m ml.evaluate_agents                # đánh giá truy hồi (có/không chunk) + luật an toàn
```

**Toàn bộ bằng Docker:** `docker compose up --build`.

**LLM (tùy chọn):** đặt `LLM_PROVIDER=gemini` + `GEMINI_API_KEY`, hoặc `LLM_PROVIDER=ollama`. Mặc định (`none`) câu trả lời được trích xuất từ tài liệu kèm trích dẫn.

## API

| Endpoint | Mô tả |
|---|---|
| `GET /api/health` | Trạng thái, backend đồ thị (neo4j / memory), mô hình |
| `POST /api/chat` | `{question, history}` → câu trả lời, nguồn, quan hệ KG, trace |
| `POST /api/assess` | `{kind: cdc\|pima, features, measurements, glucose_unit?}` → dự đoán, giải thích, cờ luật + cờ mâu thuẫn, `report`, kế hoạch, trace, `request_id`; dữ liệu lỗi → 422 |
| `GET /api/audit/{request_id}` | Bản ghi kiểm toán của một yêu cầu (thông điệp từng agent, phiên bản mô hình, cờ, lỗi) |
| `POST /api/forecast` | `{readings, hours?, steps?}` → thống kê, dự báo, cảnh báo |
| `POST /api/whatif` | Điểm nguy cơ trước/sau khi thay đổi đặc trưng |
| `POST /api/plan` | Kế hoạch DQN từ hồ sơ |
| `GET /api/graph?entity=` | Đồ thị con quanh thực thể |
| `GET /api/metrics` | Kết quả đánh giá mô hình |

## Cấu trúc thư mục

```
dia-agent/
├── app/
│   ├── agents/          # coordinator_graph, rule, prediction, explanation, knowledge,
│   │                    # recommendation, monitoring, consultant, profile_extractor
│   ├── kb/              # graph_store (Neo4j / networkx), document_retriever (TF-IDF)
│   ├── config.py · schemas.py · llm_client.py · main.py
├── ml/                  # data_loader, torch_models, training scripts, rl_environment,
│                        # build_knowledge_graph, ingest_knowledge (+ kb_ingest/), evaluate_agents
├── knowledge/           # documents.json (16 tài liệu), web_sources.json, pdf_sources.json, kg_triples.json (44 thực thể, 54 quan hệ),
│                        # DB_diabet.cypher (script Neo4j sinh từ JSON), evaluation_benchmark.json
├── frontend/            # mã nguồn giao diện React + shadcn/ui (Vite)
├── web/                 # bản build của frontend/, FastAPI phục vụ trực tiếp
├── experiments/         # thực nghiệm cho tiểu luận: ML cơ bản, CNN, RNN, GCN
├── artifacts/           # models/, reports/, figures/
├── tests/               # unit + end-to-end (pytest)
├── docs/images/         # ảnh minh họa README
├── Dockerfile · docker-compose.yml · requirements.txt · .env.example
```

## Dữ liệu

Dữ liệu thô **không** nằm trong repo; đặt tại `../data/raw` (hoặc đặt biến `DATA_DIR`).

| Tệp | Nguồn | Dùng cho |
|---|---|---|
| `cdc_diabetes_health_indicators.csv` | [UCI 891 – CDC BRFSS 2015](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators) | Phân loại theo lối sống |
| `pima.csv` | [Pima Indians Diabetes](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv) | Phân loại theo chỉ số lâm sàng |
| `kahn/Diabetes-Data/data-*` | [UCI 34 – Diabetes](https://archive.ics.uci.edu/dataset/34/diabetes) | Dự báo đường huyết |
| `diabetes_data_upload.csv` | [UCI 529 – Early Stage Diabetes](https://archive.ics.uci.edu/dataset/529/early+stage+diabetes+risk+prediction+dataset) | Thực nghiệm bổ sung |

Kho tri thức được biên soạn từ ADA Standards of Care 2025, WHO, CDC, NIDDK và Quyết định 5481/QĐ-BYT; chưa được chuyên gia y khoa thẩm định độc lập.

## Kiểm thử và đánh giá

```bash
pytest -q                     # 91 test: Patient Data, luật mâu thuẫn, Audit, ingestion (fixture cục bộ, không mạng), Rule, API end-to-end
python -m ml.evaluate_agents  # Recall@k, MRR (có/không chunk web/PDF), từ chối ngoài phạm vi, luật an toàn
```

Test chạy với đồ thị trong bộ nhớ (`GRAPH_BACKEND=memory`), không dùng chunk web/PDF và ghi audit vào thư mục tạm nên không cần Neo4j hay mạng.

Lưu ý khi đọc số liệu có chunk: nhãn benchmark là tài liệu thủ công nên Recall giảm khi chunk web cạnh tranh hợp lệ; chỉ số "đúng chủ đề" đã loại trừ thiên lệch này. Ngưỡng cổng miền 0,20 được chọn sau khi thấy 2/6 câu ngoài phạm vi lọt qua ở 0,15 (benchmark nhỏ, có rủi ro quá khớp).

## Quy trình Git

- `main`: nhánh ổn định, chỉ nhận thay đổi qua Pull Request.
- `feature/*`: phát triển tính năng; commit theo [Conventional Commits](https://www.conventionalcommits.org/) (`feat(ml)`, `feat(kb)`, `feat(agents)`, `feat(api)`, `feat(web)`, `test`, `build`, `docs`, `fix`, `chore`).
- Không commit dữ liệu thô, `.env`, môi trường ảo; mô hình nhỏ và báo cáo đánh giá được version hóa để tái lập kết quả.

## Giới hạn

- Dữ liệu huấn luyện từ Hoa Kỳ (CDC, Pima, Kahn), chưa đánh giá trên dân số Việt Nam; xác suất chưa được hiệu chỉnh.
- Rule Agent dựa trên mẫu, có thể bỏ sót cách diễn đạt khác; trích hồ sơ từ chat dựa trên luật.
- Môi trường RL là mô phỏng tự thiết kế; DQN có dấu hiệu khai thác hàm thưởng (chọn "khám bác sĩ" nhiều).
- Bộ đánh giá truy hồi/an toàn nhỏ; ngưỡng cổng miền được chọn trên chính bộ đánh giá.
- Chưa có xác thực người dùng, giới hạn tần suất, giám sát.
