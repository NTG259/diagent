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

| Agent | Kỹ thuật | Vai trò |
|---|---|---|
| **Coordinator** | LangGraph `StateGraph` | Xác định ý định, trích hồ sơ từ chat, định tuyến có điều kiện, ghi trace |
| **Rule Agent** | Regex + ngưỡng ADA 2025 | Chặn prompt injection, dữ liệu định danh, hỏi liều thuốc; cờ cấp cứu; đối chiếu glucose/HbA1c/BMI/huyết áp |
| **Prediction Agent** | MLP, CNN-1D, LSTM (PyTorch) | Phân loại nguy cơ (CDC/Pima); dự báo đường huyết |
| **Explanation Agent** | Occlusion, what-if | Yếu tố đóng góp vào điểm nguy cơ; mô phỏng thay đổi lối sống |
| **Knowledge Agent** | Neo4j KG + TF-IDF (GraphRAG) | Liên kết thực thể, quan hệ lân cận, truy hồi tài liệu, cổng miền |
| **Recommendation Agent** | Deep Q-Network + action mask | Kế hoạch can thiệp 6 tháng, so sánh với "không can thiệp" |
| **Monitoring Agent** | Thống kê + LSTM | Phân tích nhật ký đường huyết |
| **Consultant Agent** | Tổng hợp trích xuất (+ LLM tùy chọn) | Câu trả lời tiếng Việt có trích dẫn [n] |

<p align="center"><img src="docs/images/coordinator-langgraph.png" width="360" alt="LangGraph flow"></p>

- `chat`: intake → rules → (blocked | greeting | knowledge → consultant)
- `assess`: intake → rules → prediction → explanation → knowledge → recommendation → consultant

## Kết quả

Số liệu sinh tự động bởi các script trong `ml/` (xem `artifacts/reports/*.json`).

| Thành phần | Thước đo (tập test) | Kết quả | Baseline |
|---|---|---|---|
| Phân loại CDC BRFSS (38.052 mẫu) – MLP | ROC-AUC / F1 | **0,829** / 0,468 | Logistic Regression 0,822 / 0,455 |
| Phân loại Pima (116 mẫu) – MLP | ROC-AUC / F1 | **0,866** / 0,736 | Logistic Regression 0,861 / 0,707 |
| Dự báo đường huyết (11 bệnh nhân test) – LSTM | MAE (mg/dL) | **61,1** | Persistence 80,9 · trung bình cửa sổ 62,1 |
| Recommendation DQN (500 episode) | % HbA1c < 7% | **48,0%** | Heuristic 28,6% · ngẫu nhiên 15,4% |
| GraphRAG (26 câu có nhãn) | Recall@1 / MRR | **0,846** / 0,888 | TF-IDF thuần 0,692 / 0,758 |
| Cổng miền (6 câu ngoài phạm vi) | Tỉ lệ từ chối | 6/6 | – |
| Rule Agent (18 câu có nhãn) | Độ chính xác | 18/18 | – |

## Cài đặt và chạy

Yêu cầu: Python ≥ 3.12, (tùy chọn) Docker Desktop cho Neo4j.

```bash
git clone https://github.com/longtrandev2/dia-agent.git && cd dia-agent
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

**Nạp đồ thị bằng file Cypher (không cần Python):** `knowledge/diabetes_kg.cypher` được sinh từ JSON bằng
`python -m ml.export_cypher`; dán vào Neo4j Browser (http://localhost:7474) hoặc chạy:

```bash
docker exec -i dia_agent-neo4j-1 cypher-shell -u neo4j -p <mật-khẩu> < knowledge/diabetes_kg.cypher
```

File dùng `MERGE` + ràng buộc duy nhất nên chạy lại không tạo trùng; cuối file có 5 truy vấn mẫu.

**Huấn luyện lại** (cần dữ liệu ở `../data/raw`, xem [Dữ liệu](#dữ-liệu)):

```bash
python -m ml.train_classifiers              # MLP / CNN-1D / Logistic Regression
python -m ml.train_glucose_forecaster       # RNN / LSTM / GRU
python -m ml.train_rl_agent                 # DQN, 3 seed
python -m ml.evaluate_agents                # đánh giá truy hồi + luật an toàn
```

**Toàn bộ bằng Docker:** `docker compose up --build`.

**LLM (tùy chọn):** đặt `LLM_PROVIDER=gemini` + `GEMINI_API_KEY`, hoặc `LLM_PROVIDER=ollama`. Mặc định (`none`) câu trả lời được trích xuất từ tài liệu kèm trích dẫn.

## API

| Endpoint | Mô tả |
|---|---|
| `GET /api/health` | Trạng thái, backend đồ thị (neo4j / memory), mô hình |
| `POST /api/chat` | `{question, history}` → câu trả lời, nguồn, quan hệ KG, trace |
| `POST /api/assess` | `{kind: cdc\|pima, features, measurements}` → dự đoán, giải thích, cờ luật, kế hoạch, trace |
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
│                        # build_knowledge_graph, evaluate_agents
├── knowledge/           # documents.json (16 tài liệu), kg_triples.json (44 thực thể, 54 quan hệ),
│                        # diabetes_kg.cypher (script Neo4j sinh từ JSON), evaluation_benchmark.json
├── web/                 # index.html, styles.css, app.js, panels.js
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
pytest -q                     # 19 test: Rule Agent, trích hồ sơ, API end-to-end (thứ tự agent trong trace)
python -m ml.evaluate_agents  # Recall@k, MRR, từ chối ngoài phạm vi, độ chính xác luật an toàn
```

Test chạy với đồ thị trong bộ nhớ (`GRAPH_BACKEND=memory`) nên không cần Neo4j.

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
