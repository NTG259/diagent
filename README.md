# DiaAgent – Hệ đa agent hỗ trợ tư vấn bệnh đái tháo đường

Nguyên mẫu học thuật cho môn *Phát triển các hệ thống thông minh* (PTIT). Hệ thống kết hợp
Deep Learning (phân loại nguy cơ, dự báo đường huyết), Knowledge Graph Neo4j + RAG, luật an toàn/lâm sàng
và học tăng cường (DQN), được điều phối bởi một Coordinator viết bằng LangGraph.

> Không phải thiết bị y tế. Kết quả chỉ phục vụ giáo dục sức khỏe, không dùng để chẩn đoán hay kê đơn.

## Kiến trúc

```
Người dùng ── Web UI (HTML/JS) ── FastAPI ── Coordinator (LangGraph StateGraph)
                                              ├─ Rule Agent ............ luật an toàn + ngưỡng ADA
                                              ├─ Prediction Agent ...... MLP/CNN-1D (CDC, Pima), LSTM dự báo đường huyết
                                              ├─ Explanation Agent ..... yếu tố đóng góp (occlusion) + what-if
                                              ├─ Knowledge Agent ....... GraphRAG: Neo4j KG + TF-IDF retrieval
                                              ├─ Recommendation Agent .. DQN lập kế hoạch can thiệp lối sống
                                              ├─ Monitoring Agent ...... phân tích nhật ký đường huyết (TIR, CV, xu hướng)
                                              └─ Consultant Agent ...... tổng hợp câu trả lời có trích dẫn
```

Luồng `chat`: intake → rules → (blocked | greeting | knowledge → consultant).
Luồng `assess`: intake → rules → prediction → explanation → knowledge → recommendation → consultant.
Câu chat có hồ sơ sức khỏe (tuổi, BMI, huyết áp…) + hỏi về nguy cơ được tự động chuyển sang luồng `assess`.

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `app/agents/` | Các agent và đồ thị điều phối `coordinator_graph.py` |
| `app/kb/` | `graph_store.py` (Neo4j / networkx), `document_retriever.py` (TF-IDF) |
| `app/main.py` | REST API + phục vụ giao diện web |
| `ml/` | Nạp dữ liệu, mô hình PyTorch, script huấn luyện, môi trường RL, nạp KG vào Neo4j |
| `knowledge/` | 16 tài liệu tiếng Việt có nguồn (ADA, WHO, CDC, NIDDK, Bộ Y tế) + bộ ba đồ thị tri thức |
| `web/` | Giao diện 5 tab: Tư vấn, Đánh giá nguy cơ, Dự báo đường huyết, Đồ thị tri thức, Mô hình |
| `artifacts/` | Mô hình đã huấn luyện, báo cáo JSON, biểu đồ đánh giá |
| `experiments/` | Thực nghiệm cho tiểu luận (ML cơ bản, CNN, RNN, GCN) |
| `tests/` | Kiểm thử đơn vị và end-to-end |

## Dữ liệu (đặt tại `../data/raw`, ngoài repo)

| Bộ dữ liệu | Dùng cho | Nguồn |
|---|---|---|
| `cdc_diabetes_health_indicators.csv` (253.680 dòng) | Phân loại nguy cơ theo lối sống | UCI id 891 (CDC BRFSS 2015) |
| `pima.csv` (768 dòng) | Phân loại theo chỉ số lâm sàng | Pima Indians Diabetes |
| `kahn/Diabetes-Data/` (70 bệnh nhân) | Dự báo đường huyết LSTM/GRU | UCI id 34 |
| `diabetes_data_upload.csv` (520 dòng) | Thực nghiệm bổ sung | UCI id 529 |

## Cài đặt và chạy

```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 1) Huấn luyện (sinh artifacts/models, reports, figures)
python -m ml.train_classifiers
python -m ml.train_glucose_forecaster
python -m ml.train_rl_agent

# 2) (Tùy chọn) Neo4j
docker compose up -d neo4j
python -m ml.build_knowledge_graph

# 3) Chạy hệ thống
uvicorn app.main:app --port 8000      # mở http://localhost:8000 ; tài liệu API: /docs
pytest -q
```

Hoặc toàn bộ bằng Docker: `docker compose up --build` (cần có `artifacts/` đã huấn luyện).
Không có Neo4j, hệ thống tự dùng đồ thị trong bộ nhớ (cùng dữ liệu). LLM là tùy chọn (`LLM_PROVIDER=ollama|gemini`);
mặc định câu trả lời được trích xuất từ tài liệu kèm trích dẫn.

## API chính

| Endpoint | Mô tả |
|---|---|
| `GET /api/health` | Trạng thái, backend đồ thị, mô hình |
| `POST /api/chat` | Hỏi đáp qua Coordinator (`question`, `history`) |
| `POST /api/assess` | Đánh giá nguy cơ đa agent (`kind`: cdc/pima, `features`, `measurements`) |
| `POST /api/forecast` | Monitoring + dự báo đường huyết (`readings`) |
| `POST /api/whatif` | Mô phỏng thay đổi chỉ số |
| `POST /api/plan` | Kế hoạch DQN từ hồ sơ |
| `GET /api/graph` | Đồ thị con quanh một thực thể |
| `GET /api/metrics` | Kết quả đánh giá mô hình |
