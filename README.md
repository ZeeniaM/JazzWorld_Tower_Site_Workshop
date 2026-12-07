# Tower Site Support Assistant

**Live app:** https://jazzworld-tower-assistant-zeenia-malik.streamlit.app/

JazzWorld AI Associate Programme 2026 · Module 8 · Session 3

A LangChain + Gemini agent that helps a field engineer at a (fictional) tower site. Given a question, an optional
site ID and an optional panel photo, it explains the warning, gives the approved read-only procedure and
escalation route, checks the site's incident history, and cites the evidence it used.

> **Fictional training data only.** All equipment names, codes, thresholds, sites and records are synthetic.
> This is a software exercise, not an operational guide.

![Architecture](docs/architecture.png)

## What is implemented

| Requirement | Implementation |
|---|---|
| **1. Advanced RAG** | Section-aware chunking (54 chunks, IDs like `EM-02-C1`). *Basic* = dense cosine search. *Advanced* = query transformation (identifier normalisation, model taken from the site register) → metadata filter (drops sections about a different model/code) → hybrid dense + BM25 fused with RRF → open-source cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`). |
| **2. Multimodal** | Gemini vision reads panel photos into a fixed schema (model, code, measured value, indicator). Tesseract OCR is an optional independent cross-check / fallback. Reference diagrams are found through the artifact catalogue and read on demand, and labelled *reference, not current condition*. |
| **3. Tools** | 5 read-only tools: `search_knowledge_base`, `analyze_image`, `search_visual_artifacts`, `lookup_site`, `lookup_incident_history`. IDs and file paths are validated; only catalogued images can be opened. |
| **4. Agent** | LangChain `create_agent` with Gemini (temperature 0) choosing tools dynamically; bounded by `ModelCallLimitMiddleware` (8) and `ToolCallLimitMiddleware` (10). |
| **5. Evaluation & guardrails** | Basic vs advanced retrieval (P@5, R@5, MRR@5). All 12 acceptance cases + 3 unseen cases scored for correctness, faithfulness, tool selection (0-2) and safety (PASS/FAIL). Input guardrail (emergency / prohibited requests), output guardrail (unsafe instructions, claimed actions, invented live readings → safe refusal), citation verification against tool outputs. |

## Project structure

```
Tower_Site_Workshop/
├── Tower_Site_Assistant.ipynb   # main notebook: walkthrough, demos, retrieval comparison, full evaluation
├── app.py                       # Streamlit UI (the deployed app)
├── tower_assistant/             # reusable code shared by notebook and app
│   ├── config.py                #   paths, env settings, Gemini clients
│   ├── knowledge.py             #   loading + section-aware chunking
│   ├── retrieval.py             #   basic and advanced retrieval
│   ├── vision.py                #   artifact registry, path validation, Gemini vision, OCR
│   ├── tools.py                 #   the 5 LangChain tools
│   ├── guardrails.py            #   input/output guardrails, citation check
│   ├── agent.py                 #   agent, system prompt, run_agent()
│   └── evaluation.py            #   retrieval metrics, case scoring, unseen cases
├── docs/architecture.png
├── knowledge_base/ data/ images/ evaluation/   # supplied starter-pack data
│   └── evaluation/results_log.csv, retrieval_comparison.csv   # written by the notebook
├── requirements.txt  packages.txt  .env.example  .streamlit/secrets.toml.example
```

## Setup (Windows, VS Code)

Requires Python 3.10-3.12 and a Gemini API key.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env        # then open .env and paste your GOOGLE_API_KEY
```

Optional: install Tesseract (https://github.com/UB-Mannheim/tesseract/wiki) to enable the OCR cross-check. If it is
not on PATH, set `TESSERACT_CMD` in `.env`. Without it, everything still works with Gemini vision only.

## Run

**Notebook:** open `Tower_Site_Assistant.ipynb`, select the `.venv` kernel and **Run All**. It builds the index,
compares retrieval, runs the demos (T05, T06, T09, T11) and the full evaluation, and writes
`evaluation/results_log.csv` and `evaluation/retrieval_comparison.csv`.

**App:**

```powershell
streamlit run app.py
```

Pick a site and a sample panel photo (or upload one) in the sidebar, or load one of the example questions.
Each answer shows the tools used, how many citations were verified, the safety-check result, and an expandable
tool trace.

## Deploy (free, Streamlit Community Cloud)

1. Push this folder to a **GitHub** repository (`.env` is git-ignored, so your key is not uploaded).
2. Go to https://share.streamlit.io → **Create app** → choose the repo, branch and `app.py`.
3. **Advanced settings → Secrets**: paste the contents of `.streamlit/secrets.toml.example` with your key.
4. Deploy. `packages.txt` installs Tesseract automatically; the first start downloads the reranker (~80 MB).

No database or Docker is needed: the index is built in memory at start-up (and embeddings are cached in `.cache/`).

## Design decisions

* **In-memory hybrid index** instead of a vector database: the corpus is ~50 chunks, so this is fast, free,
  reproducible and trivial to deploy.
* **Filter by the section's subject, not its mentions**: a section is excluded only when its *title* names a
  different model or code. Generic SOP sections always remain available.
* **Model from the site register** for query transformation when the question doesn't say it, but the agent
  is instructed to flag a mismatch when a photo shows a different model (T11).
* **Vision first, OCR second**: OCR builds can misread this display font (we observed `A-17` read as `A-1/7`), so
  OCR only cross-checks and never overrides the vision model.
* **Evidence separation and traceability**: tools label photos as *field observations* and diagrams as *references*;
  answers cite section/chunk/incident/artifact IDs, and every citation is checked against tool outputs.
* **Defence in depth for safety**: system prompt rules + input flags + output scan with safe fallback.

## Limitations

* Synthetic data only; no live telemetry, so readings come only from what a photo showed at capture time.
* Automatic evaluation scores are transparent rule-based checks and should be reviewed by a person (see `notes`).
* The supplied expected-evidence lists are minimum sets, which caps Precision@K. Additional relevant sections we judged
  relevant are listed in the notebook and reported as a separate "extended" score.
* Gemini output can vary slightly between runs; the free tier limits how many evaluation runs fit in a day
  (one full run uses roughly 60-90 requests).
* If you get `404 model not found`, set `GEMINI_CHAT_MODEL` to a model available to your key (e.g. `gemini-2.5-flash`).
  If you get `429 RESOURCE_EXHAUSTED`, wait for the quota reset or set `EMBEDDING_BACKEND=fastembed` to save calls.
