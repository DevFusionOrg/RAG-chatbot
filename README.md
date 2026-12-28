# RAG Chatbot — AI Customer Support & Lead Intelligence

> **Summer Internship Project at INFOTECHMON PVT. LTD.** · **[Live Demo](https://rag-chatbot-three-pi.vercel.app/)**

Full-stack **Retrieval-Augmented Generation (RAG)** customer support platform built with **FastAPI**, **React + TypeScript**, **FAISS**, **MongoDB Atlas**, and **Google Gemini** (with OpenAI fallback). Beyond document-grounded Q&A with source citations, the system performs **automated intent classification, entity extraction, lead scoring (0–100), and admin analytics**, and includes a **reproducible latency & retrieval evaluation suite**.

---

## Architecture

```text
React + TypeScript (Chat / Admin)
        │  REST + HTTP-only JWT Cookies
        ▼
FastAPI Backend (/api/chat, /api/documents, /api/analytics, /api/auth)
   ├──► Sync Critical Path: Query Embedding ─► Cached FAISS ─► LLM Answer + Citations ─► MongoDB
   └──► Async BackgroundTasks: LLM Intent Classification ─► Lead Extraction & Scoring (0–100)
```

## Key Engineering Highlights

- **Document-Grounded RAG & Ingestion:** Supports `.pdf`, `.docx`, and `.txt` uploads chunked via `RecursiveCharacterTextSplitter` (`chunk_size=500`, `chunk_overlap=50` default), embedded with `models/gemini-embedding-001`, and indexed in **FAISS** with source-level citations and session memory.
- **Serving Path Optimization:** Mtime-checked in-memory FAISS & client caching eliminates per-request disk deserialization (`30.6 ms` cold load), and offloading post-response intent/lead processing to FastAPI `BackgroundTasks` cuts `/api/chat` critical-path latency by **33.2% at p50** and **59.8% at p95**.
- **Automated Lead Intelligence:** Classifies queries (`Support`, `Sales`, `Pricing`, `Complaint`) with keyword fallback, extracts contact entities (`name`, `email`, `company`), and scores leads (`0–100`) for the admin dashboard.
- **Auth & Admin Console:** `bcrypt` password hashing, HTTP-only JWT cookies, role-based access (`User` / `Admin`), thumbs up/down feedback tracking, and Recharts analytics.

---

## Quantitative Benchmarks & Ablation

Evaluated with [`benchmarks/run_eval.py`](benchmarks/run_eval.py), [`benchmarks/chat_endpoint_bench.py`](benchmarks/chat_endpoint_bench.py), and [`benchmarks/faiss_scaling.py`](benchmarks/faiss_scaling.py) over **36 curated policy queries** (`25` single-doc + `5` multi-doc + `6` out-of-corpus unanswerable queries in [`benchmarks/test_queries.json`](benchmarks/test_queries.json)).

### 1. Stage Latency Breakdown (`top_k=4`, `chunk_size=500`, Paced + Streaming TTFT)

| Pipeline Stage | p50 (ms) | p95 (ms) | Mean (ms) | Share of E2E (p50) |
|---|---:|---:|---:|---:|
| Query Embedding (`gemini-embedding-001`) | 473.93 | 819.35 | 532.65 | 33.9% |
| FAISS Vector Search (Local CPU, 31 chunks) | 0.46 | 1.02 | 0.54 | 0.0% |
| **Retrieval Subtotal (Embed + FAISS)** | **474.60** | **820.20** | **533.19** | **34.0%** |
| LLM Time-to-First-Token (`TTFT`) | 746.87 | 32107.66 | 4481.94 | 53.5% |
| LLM Generation Total (`gemini-3.1-flash-lite`) | 875.46 | 32344.21 | 4616.09 | 62.7% |
| **End-to-End RAG Pipeline** | **1396.69** | **32837.74** | **5149.52** | **100.0%** |

- **Bottleneck insight:** Local FAISS search takes `0.46 ms` at p50; **99.9%** of retrieval time is the remote embedding RPC, while `TTFT` makes up **85.3%** of median LLM generation (`~129 ms` decode after first token; Free-Tier API queueing drives the `32.1 s` p95 tail).

### 2. HTTP `/api/chat` Optimization (Before vs. After)

Measured over 6 paced requests on Uvicorn (auth & MongoDB stubbed in-memory to isolate RAG + intent latency):

| `/api/chat` Variant | p50 (ms) | p95 (ms) | Mean (ms) |
|---|---:|---:|---:|
| Before (Cold `FAISS.load_local` + Sync Intent LLM) | 2448.14 | 6018.14 | 3317.12 |
| **After (Cached FAISS + `BackgroundTasks` Intent)** | **1635.64** | **2420.19** | **1690.45** |
| **Reduction** | **-33.2%** | **-59.8%** | **-49.0%** |

### 3. Retrieval, Answer Quality & Out-of-Corpus Refusal Ablation

Comparing `chunk_size ∈ {300, 500}` (`overlap=50`) × `top_k ∈ {3, 4, 5}` on evidence retrieval (**Fact Hit@k**), deterministic answer fact coverage (**Answer Fact Hit / Recall**), strict `temperature=0.0` **LLM-as-a-Judge** completeness (`n=24` parsed answerable queries), and abstention on **6 unanswerable queries** (`Refusal Acc`):

| Chunk Size | Top-k | Fact Hit@k (Multi-Doc) | Avg Context (chars) | Answer Fact Hit (Recall) | Judge Completeness (1–5) | Out-of-Corpus Refusal (`6q`) |
|---:|---:|---:|---:|---:|---:|---:|
| 300 | 3 | 86.7% (40.0%) | 669 | 83.3% (93.3%) | 4.71 (`22/24` pass) | 100.0% (`6/6`) |
| 500 | 4 | 96.7% (80.0%) | 1283 | 90.0% (96.1%) | 4.96 (`24/24` pass) | 100.0% (`6/6`) |
| **300** | **5** | **100.0% (100.0%)** | **1072** | **93.3% (97.8%)** | **5.00 (`24/24` pass)** | **100.0% (`6/6`)** |

- `Doc Hit@k` / `Doc Recall@k` saturated at `100.0%` on the 10-file corpus, whereas **Fact Hit@k** and **Answer Fact Hit** exposed chunk-boundary misses: `300 / k=5` improved `Answer Fact Hit` (`93.3%` vs. `90.0%`) with **16.4% fewer context characters** than `500 / k=4`.
- **Out-of-corpus L2 separation:** On `500 / k=4`, top-1 FAISS L2 distance was `0.50` p50 (`0.42–0.60`) for in-corpus queries vs. `0.61` p50 (`0.51–0.65`) for unanswerable queries—showing a `0.51–0.60` overlap band that motivates adding a reranker/threshold gate.

### 4. FAISS Index Scaling (`N=10,000` & `N=50,000`, `dim=3072`)

Single-query CPU search latency vs. `Recall@5` against exact `IndexFlatL2` on overlapping clustered 3072-d unit vectors (`1,000` clusters, `200` queries):

| Vectors (N) | Index Type | Parameter | Recall@5 | p50 (ms) | p95 (ms) | Speedup vs. Flat |
|---:|---|---|---:|---:|---:|---:|
| 10,000 | `IndexFlatL2` (Exact) | `-` | 100.0% | 17.950 | 21.790 | 1.0x |
| 10,000 | `IndexIVFFlat` (`nlist=100`) | `nprobe=1` / `4` / `16` | 88.9% / 97.1% / 99.7% | 0.390 / 2.710 / 4.450 | 4.240 / 3.540 / 5.390 | up to 46.0x |
| 10,000 | `IndexHNSWFlat` (`M=32`) | `efSearch=16` / `64` | 98.7% / 99.7% | 1.350 / 2.360 | 2.540 / 3.050 | 13.3x / 7.6x |
| 50,000 | `IndexFlatL2` (Exact) | `-` | 100.0% | 88.270 | 125.340 | 1.0x |
| 50,000 | `IndexIVFFlat` (`nlist=223`) | `nprobe=1` / `4` | 99.9% / 100.0% | 0.810 / 7.140 | 4.510 / 9.400 | 109.0x / 12.4x |
| 50,000 | `IndexHNSWFlat` (`M=32`) | `efSearch=16` / `64` | 93.9% / 100.0% | 0.860 / 1.930 | 1.850 / 4.040 | 102.6x / 45.7x |

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Backend** | Python, FastAPI, Uvicorn, Pydantic, Python-JOSE (JWT), Passlib (`bcrypt`) |
| **AI / RAG** | LangChain, FAISS (`faiss-cpu`), Google Gemini (`gemini-3.1-flash-lite`, `gemini-embedding-001`), OpenAI fallback |
| **Frontend** | React, TypeScript, Vite, React Router, Tailwind CSS, Axios, Recharts |
| **Data & Deploy** | MongoDB Atlas, local FAISS vector index, Docker, Render (backend), Vercel (frontend) |

---

## Quick Start

```bash
# 1. Clone & install backend
git clone https://github.com/dushyantrajotia/RAG-chatbot.git
cd RAG-chatbot
python -m venv venv && venv\Scripts\activate   # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt

# 2. Configure .env (see .env.example)
# GEMINI_API_KEY, OPENAI_API_KEY (optional fallback), MONGO_URI, JWT_SECRET, JWT_ALGORITHM, FRONTEND_ORIGIN

# 3. Install frontend & run both servers
npm install
uvicorn app.main:app --reload   # Backend: http://127.0.0.1:8000/docs
npm run dev                     # Frontend
```

### Run Benchmarks & Tests

```bash
python -m unittest discover -s tests -v     # Offline unit tests
python -m benchmarks.run_eval               # 36-query latency (TTFT), retrieval, answer-quality & refusal eval
python -m benchmarks.chat_endpoint_bench    # /api/chat Before-vs-After critical-path comparison
python -m benchmarks.faiss_scaling          # FAISS Flat vs IVFFlat vs HNSWFlat (10K & 50K)
```

Raw outputs are saved in [`benchmarks/results.json`](benchmarks/results.json), [`benchmarks/chat_endpoint_results.json`](benchmarks/chat_endpoint_results.json), and [`benchmarks/faiss_scaling_results.json`](benchmarks/faiss_scaling_results.json).

---

## Authors

**Dushyant Rajotia** ([GitHub](https://github.com/dushyantrajotia)) & **Manul Sahu** ([GitHub](https://github.com/manulsahu)) — B.Tech CSE (AI / ML & Full-Stack Development)
