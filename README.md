# Enterprise Knowledge Assistant with Advanced RAG

An employee knowledge assistant for a fictional company. Employees ask questions in plain English and get answers taken only from the company's policy documents, with the sources cited. It runs entirely on your own machine, for free.

> IIT Patna USDC: GenAI Development Program, Final Evaluation Project (Batch 2), **Project 2: Enterprise Knowledge Assistant with Advanced RAG**.
> **Author:** Somanath Barik

**About the sample data:** the 10 policy documents in `data/documents/` were written for this training project. Their content (leave days, limits, tools, contacts) is **fictional and is not the policy of any real organisation**. Every document says so, and the email addresses use the reserved `.example` domain.

## Contents

- [Problem statement](#problem-statement)
- [Solution overview](#solution-overview)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Setup](#setup)
- [Configuration (environment variables)](#configuration-environment-variables)
- [Ingesting documents](#ingesting-documents)
- [Running the app](#running-the-app)
- [Sample inputs and outputs](#sample-inputs-and-outputs)
- [Evaluation results](#evaluation-results)
- [Key design decisions](#key-design-decisions)
- [Limitations and future improvements](#limitations-and-future-improvements)
- [Troubleshooting](#troubleshooting)

## Problem statement

Company knowledge is spread across many documents (HR handbooks, leave, travel, IT security and benefits policies, FAQs) in different formats. Employees struggle to find specific answers ("How many leave days can I carry forward?", "Who approves a ₹60,000 expense claim?"), and HR and IT teams answer the same questions repeatedly. A plain "chat with a PDF" app is not good enough:
- It misses exact terms such as policy codes.
- It forgets the conversation.
- It invents answers when the documents are silent.
- It doesn't say where an answer came from.

## Solution overview

A Retrieval-Augmented Generation (RAG) application that:

1. **Ingests** PDF, DOCX, TXT and Markdown files from a local folder.
   - Splits them into chunks that keep page and section information.
   - Embeds them with a local model and stores them in a local **FAISS** index.
   - Ingestion is incremental: unchanged files are skipped, changed files re-indexed, deleted files removed.
2. **Retrieves** with **hybrid search**:
   - Semantic vector search and **BM25** keyword search, combined with **Reciprocal Rank Fusion**.
   - A local **cross-encoder reranker** then picks the 5 most relevant chunks from 20 candidates.
3. **Remembers the conversation**: follow-ups such as *"What about carry-forward?"* are rewritten into standalone questions before searching.
4. **Answers only from the documents**, citing them (`Sources: Leave_Policy.pdf (p.2)`).
   - If nothing relevant is found, a **relevance gate** returns "not found" without calling the LLM.
   - The prompt forbids unsupported claims.
5. **Answers small talk instantly.** "Hi", "thanks" or "who are you?" get an immediate reply without searching or calling the LLM.
6. **Runs in a Streamlit chat UI** that shows how each answer was produced (the chunks, their scores and the rewritten question):
   - live progress, with the answer streamed word by word;
   - a model picker;
   - **saved chat history** (kept for 30 days, configurable);
   - settings inside the input box, and chat history in the sidebar.

The LLM is **pluggable**: Ollama (local, free, the default), Google Gemini (free tier) or OpenAI. One line in `.env` switches between them.

## Architecture

![Architecture diagram](assets/architecture.png)

```mermaid
flowchart LR
    subgraph ING["1 - Ingestion: python -m app.ingest, or the Documents button"]
        D["data/documents<br/>PDF, DOCX, TXT, MD"] --> L["loaders.py<br/>text + page / section"]
        L --> C["chunking.py<br/>800 chars, 120 overlap"]
        C --> E["embeddings.py<br/>bge-small-en-v1.5"]
        E --> V[("vectorstore/<br/>FAISS index + manifest.json")]
    end

    subgraph QA["2 - Question answering: rag_chain.py"]
        Q["Question + chat history"] --> SM{"Small talk?<br/>hi, thanks"}
        SM -- yes --> SR["Instant reply<br/>(no search, no LLM)"]
        SM -- no --> RW["memory.py<br/>rewrite follow-up<br/>into standalone question"]
        RW --> VS["Vector search<br/>top 20"]
        RW --> BM["BM25 keyword search<br/>top 20"]
        VS --> F["Fusion (RRF)"]
        BM --> F
        F --> RR["Cross-encoder rerank<br/>keep top 5"]
        RR --> G{"Best score<br/>above threshold?"}
        G -- no --> NF["Not found reply<br/>(no LLM call)"]
        G -- yes --> LLM["LLM via llm_factory.py<br/>Ollama / Gemini / OpenAI<br/>grounded prompt"]
        LLM --> A["Answer + cited sources"]
    end

    V -.-> VS
    V -.-> BM
    UI["Streamlit UI<br/>app/ui/streamlit_app.py"] --> Q
    A --> UI
    NF --> UI
    SR --> UI
```

## Technology stack

| Layer | Choice | Notes |
|---|---|---|
| Language | Python 3.13 | Tested on 3.13; 3.11+ should work (not tested) |
| Orchestration | LangChain 1.x (`langchain-core`, `langchain-text-splitters`, `langchain-community`) | Same library line as the course |
| Vector store | FAISS (`faiss-cpu`), saved to disk | The course's vector DB |
| Embeddings | `BAAI/bge-small-en-v1.5` via `langchain-huggingface` | Local, ~130 MB, no API key |
| Keyword search | BM25 (`rank-bm25`) | k1 = 1.5, b = 0.75 (course values) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` via `sentence-transformers` | Local, ~90 MB |
| LLM | Ollama (`langchain-ollama`), or Gemini / OpenAI | Chosen with `LLM_PROVIDER` |
| Document parsing | `pypdf`, `python-docx` | |
| UI | Streamlit | |
| Configuration | `pydantic-settings` + `.env` | |
| Logging | Python `logging` (console + rotating file) | `logs/app.log` |

## Project structure

```
enterprise-knowledge-assistant/
├── app/
│   ├── config.py            # every setting, validated (pydantic-settings)
│   ├── logging_setup.py     # console + rotating file logs
│   ├── llm_factory.py       # ollama | gemini | openai, plus readiness checks
│   ├── loaders.py           # PDF / DOCX / TXT / MD -> text with page/section
│   ├── chunking.py          # 800/120 chunks, stable ids, contextual headers
│   ├── embeddings.py        # local bge-small embedding model
│   ├── vectorstore.py       # FAISS + incremental sync (hash manifest)
│   ├── retrieval.py         # vector, BM25, RRF / weighted fusion
│   ├── reranker.py          # cross-encoder reranking
│   ├── memory.py            # window memory + follow-up rewriting
│   ├── intents.py           # instant replies to small talk (hi, thanks, ...)
│   ├── chat_store.py        # saved chat history with expiry
│   ├── prompts.py           # rewrite + grounded answer prompts
│   ├── rag_chain.py         # the pipeline: answer + sources + scores
│   ├── ingest.py            # CLI: python -m app.ingest
│   └── ui/streamlit_app.py  # the web app
├── data/
│   ├── documents/           # 10 sample company documents (4 formats)
│   └── eval/questions.json  # 32 evaluation conversations (38 turns)
├── scripts/
│   ├── generate_sample_docs.py   # builds the sample PDFs / DOCX
│   ├── sample_doc_sources/       # their text content
│   ├── ask.py                    # ask questions from the terminal
│   ├── compare_retrieval.py      # vector vs BM25 vs hybrid vs rerank
│   └── run_eval.py               # evaluation -> outputs/sample_outputs.md
├── assets/architecture.png  # architecture diagram
├── outputs/                 # sample_outputs.md, eval_results.json
├── .streamlit/config.toml   # UI colour theme
├── .env.example  .gitignore  requirements.txt  Makefile
└── README.md
```

`vectorstore/` (the index), `chat_history/` (saved chats) and `logs/` are created at run time and are not committed.

## Setup

### Requirements

- **Python 3.11 or newer** (tested on 3.13).
- **RAM:** 8 GB minimum; 16 GB recommended. **Disk:** about 4 GB, including models.
- **No GPU needed:** everything runs on the CPU.
- **[Ollama](https://ollama.com)** for the free local LLM. Alternatively, a Gemini or OpenAI API key.

### 1. Install the project

**Linux / macOS**

```bash
git clone <your-repository-url> enterprise-knowledge-assistant
cd enterprise-knowledge-assistant
make setup          # creates .venv, installs CPU-only torch + requirements, copies .env.example to .env
source .venv/bin/activate
```

Without `make`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu   # Linux: avoids ~3 GB of CUDA libraries
pip install -r requirements.txt
cp .env.example .env
```

**Windows (PowerShell)**

```powershell
git clone <your-repository-url> enterprise-knowledge-assistant
cd enterprise-knowledge-assistant
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```

### 2. Install the LLM (Ollama, free)

1. Install Ollama from https://ollama.com/download (Windows, macOS, Linux).
2. Pull the default model, about 1.9 GB:

   ```bash
   ollama pull qwen2.5:3b
   ```

3. Check that Ollama is running: `ollama list` should show the model. On Windows and macOS the Ollama app runs it in the background; on Linux it runs as a service, or start it with `ollama serve`.

**Alternatives (no local LLM):**
- **Gemini (free tier):** create a key at https://aistudio.google.com/apikey. In `.env`, set `LLM_PROVIDER=gemini` and `GOOGLE_API_KEY=...`.
- **OpenAI (paid):** in `.env`, set `LLM_PROVIDER=openai` and `OPENAI_API_KEY=...`.

### 3. First-run downloads

On first use the app downloads two small models from Hugging Face and caches them in `~/.cache/huggingface`. No account or token is needed:
- the embedding model `BAAI/bge-small-en-v1.5` (~130 MB);
- the reranker `cross-encoder/ms-marco-MiniLM-L6-v2` (~90 MB).

## Configuration (environment variables)

All settings have working defaults; `.env` is optional. They are read from the environment or from `.env`, validated at start-up, and documented in [.env.example](.env.example).

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama`, `gemini` or `openai` |
| `LLM_TEMPERATURE` | `0.1` | Low, for literal, grounded answers |
| `LLM_MAX_TOKENS` | `350` | Maximum answer length |
| `LLM_TIMEOUT_SECONDS` | `180` | Give up on a slow LLM call after this |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Where Ollama runs |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Any model pulled with `ollama pull` |
| `OLLAMA_NUM_CTX` | `4096` | Context window requested from Ollama |
| `OLLAMA_KEEP_ALIVE` | `30m` | Keep the model loaded between questions (reloading takes seconds) |
| `GEMINI_MODEL` / `GOOGLE_API_KEY` | `gemini-2.5-flash` / empty | Gemini settings (`GEMINI_API_KEY` also accepted) |
| `OPENAI_MODEL` / `OPENAI_API_KEY` | `gpt-4o-mini` / empty | OpenAI settings |
| `DOCUMENTS_DIR` | `data/documents` | Folder to index (relative to the project root) |
| `VECTORSTORE_DIR` | `vectorstore` | Where the FAISS index and manifest are saved |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `120` | Chunking, in characters |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Hugging Face embedding model |
| `RETRIEVAL_MODE` | `hybrid` | `hybrid` (vector + BM25) or `vector` |
| `CANDIDATE_K` | `20` | Candidates retrieved before reranking |
| `HYBRID_METHOD` | `rrf` | `rrf` (Reciprocal Rank Fusion) or `weighted` |
| `RRF_K` | `60` | RRF constant |
| `VECTOR_WEIGHT` / `BM25_WEIGHT` | `0.6` / `0.4` | Weights for `weighted` fusion |
| `RERANK_ENABLED` | `true` | Use the cross-encoder |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L6-v2` | Hugging Face cross-encoder |
| `FINAL_K` | `5` | Chunks sent to the LLM |
| `RERANK_SCORE_THRESHOLD` | `-6.0` | Best reranker score below this means "not found" (no LLM call) |
| `VECTOR_SIMILARITY_THRESHOLD` | `0.60` | Same gate when reranking is off (cosine similarity) |
| `MEMORY_WINDOW_TURNS` | `4` | Previous question/answer pairs kept |
| `CHAT_HISTORY_DIR` / `CHAT_HISTORY_DAYS` | `chat_history` / `30` | Where saved chats are kept, and for how many days (`0` = don't save) |
| `LOG_DIR` / `LOG_LEVEL` | `logs` / `INFO` | Logging |

API keys are stored as `SecretStr` (masked when printed). `.env` is git-ignored: never commit it.

## Ingesting documents

The 10 sample documents are already in `data/documents/`. Index them:

```bash
python -m app.ingest            # or: make ingest
```

```
Ingestion summary
  files in folder : 10
  added           : 10 ['Benefits_Guide.pdf', 'Code_of_Conduct.docx', ...]
  updated         : 0
  removed         : 0
  unchanged       : 0
  failed          : 0
  chunks in index : 104
  time            : 8.6s
```

- **Running it again** skips unchanged files (`unchanged: 10`).
- **Adding, editing or deleting** a file and re-running updates only that file.
- **A full rebuild** is `python -m app.ingest --rebuild`.
- **The UI** has the same action under **Documents**, in the input box: **Ingest / Re-index documents**.

Supported formats are `.pdf`, `.docx`, `.txt` and `.md`. A corrupt, empty, password-protected or unsupported file is skipped and listed under `failed` with the reason; the rest are still indexed.

To regenerate the sample PDFs and DOCX files from their sources: `python scripts/generate_sample_docs.py`.

## Running the app

Run it from the project root, with the virtualenv activated (`source .venv/bin/activate`):

```bash
streamlit run app/ui/streamlit_app.py      # or: make run
```

Open http://localhost:8501. Starting from the project root also applies the colour theme in `.streamlit/config.toml`.

The layout follows familiar chat apps:

- **Left sidebar: chat history only.**
  - **New chat** starts a fresh, empty conversation (this is also how you reset).
  - A **search box** filters chats by title or content.
  - Chats are listed newest first and grouped as *Today*, *Yesterday*, *Previous 7 days*, *Previous 30 days*.
  - Click a chat to reopen and continue it (its memory is restored, so follow-ups still work); the bin icon deletes it.
  - Chats are deleted automatically after `CHAT_HISTORY_DAYS` (30 by default). They are plain JSON files on this computer with no login, so anyone using this app can see them.
- **Settings inside the input box.** The input is one rounded box pinned to the bottom of the page (`st.bottom`): you type at the top, and a small toolbar underneath, inside the same box, holds:
  - **Model picker.** It lists the Ollama models you have pulled, plus Gemini and OpenAI when their API key is in `.env`, so only options that can work are offered. Keys never appear in the UI. Switching keeps the conversation, so you can compare models on the same question.
  - **Search** popover: retrieval mode (**Hybrid** or **Vector only**), **Cross-encoder reranking** on/off, top-k and candidate count.
  - **Documents** popover: what's indexed, and the **Ingest / Re-index documents** button.
- **Header:** status badges for the LLM in use (green when ready), the number of indexed documents, and the search mode.
- **Welcome screen:** an empty chat shows topic cards (leave, travel, IT and security, benefits) with sample questions; click one to ask it.
- **Small talk** ("hi", "hii", "thanks", "who are you?") gets an instant reply, marked *Instant reply*, without searching the documents.
- **Live progress and streaming:** while a question is processed, a status panel shows each step (understanding the follow-up → searching → reranking), then the answer appears word by word.
- **Follows the answer:** sending a message scrolls it into view, and the page then glides down gently as the answer grows, like familiar chat apps. Scroll up yourself and it stops following.
- **Every answer** shows its sources as compact chips, the rewritten question for follow-ups ("Searched for …"), the model used and the time taken. **How this answer was found** expands to show each passage with its scores, all candidates before reranking, and per-step timings.

**From the terminal:**

```bash
python scripts/ask.py "What is the leave policy?" "What about carry-forward?"   # one conversation
python scripts/ask.py --mode vector --no-rerank --show-context "What does HR-LV-004 cover?"
python scripts/compare_retrieval.py      # vector vs BM25 vs hybrid vs reranked, side by side
```

## Sample inputs and outputs

The sample inputs are the 10 documents in [data/documents/](data/documents) and the 38 questions in [data/eval/questions.json](data/eval/questions.json). The documents:
- **PDF:** Leave Policy, IT Security, Benefits Guide, Incident Procedure.
- **DOCX:** Employee Handbook, Travel and Expense, Code of Conduct.
- **Markdown:** Remote/Hybrid Work, Onboarding Checklist.
- **TXT:** Company FAQ.

Topics deliberately overlap (leave appears in four documents), and some facts are best found by keyword (policy codes such as `HR-LV-004`, tool names such as `HelixDesk`), others by meaning.

[outputs/sample_outputs.md](outputs/sample_outputs.md) has **every question with the assistant's real answer, its sources and a pass/fail check**, generated by `python scripts/run_eval.py`. A few examples from that file:

**A follow-up question (memory), with small talk in between:**

```
Q: What is the hotel limit in a Tier 1 city?
A: The hotel limit in a Tier 1 city is up to ₹7,500 per night [1].
   Sources: Travel_and_Expense_Policy.docx (Hotel limits)

Q: Thanks, that was helpful
A: You're welcome! Ask me anything else about company policies.        (instant reply, 0.0 s)

Q: And for Tier 2 cities?
   (searched for: What is the hotel limit in a Tier 2 city?)
A: Hotel reimbursement in a Tier 2 city is capped at ₹5,000 per night, including taxes [1].
   Sources: Travel_and_Expense_Policy.docx (Hotel limits)
```

**A follow-up that needs several facts:**

```
Q: What is the leave policy?   ...   Q: What about carry-forward?
   (searched for: What is the policy on carry-forward of unused leave?)
A: At the end of each leave year (31 December), employees may carry forward a maximum of 10 unused
   Earned Leave days into the next leave year. Any unused Earned Leave above 10 days lapses
   automatically on 31 December and cannot be recovered. The total accumulated Earned Leave balance
   can never exceed 30 days. ... [1]
   Sources: Leave_Policy.pdf (p.2)
```

**An out-of-scope question (hallucination handling).** Off-topic questions ("What is the capital of France?") and company questions the documents don't cover ("What is the dress code?") both get a reply that says what the assistant can help with. Plain arithmetic ("What is 2+2?") is recognised instantly, without searching.

```
Q: What is the CEO's salary?
A: I'm the Employee Knowledge Assistant. I can only answer questions about company policies, such as leave,
   travel and expenses, IT security, benefits and the code of conduct, and I couldn't find an answer to this
   in the company documents. If it's a company matter, please check with HR or the relevant team.
   (no sources; best reranker score -8.35 is below the threshold -6.00, so the LLM was not called: 0.7 s)
```

## Evaluation results

`python scripts/run_eval.py` runs **32 conversations (38 turns)** from `data/eval/questions.json` through the full pipeline and writes every answer to [outputs/sample_outputs.md](outputs/sample_outputs.md). Final run with the default configuration (`qwen2.5:3b` on a laptop CPU, hybrid search + reranking):

| Category | Passed | What it tests |
|---|---|---|
| Single fact | 7 / 7 | "What is the minimum password length?" |
| Keyword | 5 / 5 | Policy codes and tool names: "What is HelixDesk?", "What is PassVault used for?" |
| Paraphrased | 4 / 5 | "Can I save my unused vacation days?" (the documents say "carry forward Earned Leave") |
| Multi-document | 2 / 3 | Answers that combine two documents |
| Follow-up | 7 / 8 | 4 two-turn chains: "And for Tier 2 cities?", "What about carry-forward?" |
| Out-of-scope | 6 / 6 | CEO salary, weather, share price, cricket, dress code, "2+2": **all 6 stopped before the LLM was called** |
| Small talk | 4 / 4 | "Hi!", "Thanks, that was helpful", and a follow-up after small talk |
| **Total** | **35 / 38 (92%)** | Earlier runs on the same set scored 32–34: the small model's wording varies between runs |

- **Retrieval:** an expected source document was in the final context for **30 / 30** in-scope turns.
- **Citations:** an expected source was cited for **30 / 30**. The support-based citation check corrected two cases the model got wrong (an answer about PassVault citing the FAQ; the carry-forward rule citing the Handbook).
- **The 3 failures** are answers that are correct but incomplete: the 3B model quoted the first rule and left out a related one (the 30-day cap next to the 10-day carry-forward; MFA next to security training; the yearly 18 days in a broad "What is the leave policy?" overview). The right passage was retrieved every time; a larger model or Gemini/OpenAI from the model picker would close this gap.
- **Speed:** median **17 s** per LLM-answered turn on CPU (streamed in the UI); off-topic questions stopped by the relevance gate take under 1 s; small talk and arithmetic are instant.

**Which local model?** Same 33 questions (before the small-talk items were added): `qwen2.5:3b` **27/33** vs `llama3.2:3b` 24/33 at the same speed, so `qwen2.5:3b` is the default. Changes made after that comparison (verified citations, follow-up rewrite fixes, prompt rules for complete answers, document codes in chunk headers) brought it to 35 / 38 in the final run.

**Retrieval stages, without the LLM** (`python scripts/run_eval.py --retrieval-only`): rank of the chunk that contains all the expected facts, for the 19 questions whose answer sits in one chunk:

| Configuration | Answer chunk ranked 1st | In top 3 | MRR |
|---|---|---|---|
| Vector only | 18 / 19 | 19 / 19 | 0.96 |
| Vector + rerank | 19 / 19 | 19 / 19 | 1.00 |
| Hybrid (RRF) | 17 / 19 | 19 / 19 | 0.95 |
| **Hybrid + rerank** (default) | **19 / 19** | 19 / 19 | **1.00** |

On this small, well-structured set, the chunk headers (document title and code) already make vector search strong, and the cross-encoder reranker fixes the remaining order. Hybrid search earns its place on exact terms the embeddings miss. For example, for "How long does the IC take to finish a POSH inquiry?" vector-only ranks an Incident Procedure chunk first; hybrid ranks the Code of Conduct chunk first, because BM25 matches the acronyms.

## Key design decisions

| Decision | Choice | Why |
|---|---|---|
| Chunk size | 800 characters, 120 overlap, recursive splitter | About one policy clause per chunk, so retrieval is precise. Stays under the 512-token limit of both the embedding model and the cross-encoder. The 15% overlap keeps boundary sentences intact. Between the course's 500/100 (labs) and 900/150 (end-to-end session). |
| Section-aware loading | PDFs split on numbered headings; DOCX/MD on headings; a `[Title (Code) \| Section]` header on every chunk, e.g. `[Leave Policy (HR-LV-004) \| 4. Carry-forward…]` | Keeps each rule with its heading and gives citations a page or section. Splitting PDFs by section raised the best reranker score for "minimum password length" from −2.1 to −0.8, and for "medical certificate" from 1.8 to 6.7. Adding the document code means "What does HR-LV-004 cover?" retrieves the Leave Policy itself, not a chunk that merely mentions the code. |
| Embeddings | Local `bge-small-en-v1.5`, normalised | Free, private, no key, works with every LLM; cosine similarity via FAISS L2. |
| Vector store | FAISS + JSON manifest | The course's choice. The manifest (SHA-256 per file and its chunk ids) makes ingestion incremental. |
| Hybrid method | BM25 + vector, fused with **RRF** (k = 60); the course's weighted fusion is available | RRF uses only ranks, so the incompatible score scales (cosine 0–1 vs BM25 0–30) don't matter, and nothing needs tuning. |
| Reranker | `ms-marco-MiniLM-L6-v2` cross-encoder, 20 → 5 | Reads question and chunk together, so it judges relevance more accurately; fast enough on CPU for 20 pairs (~0.5 s). |
| Memory | Last 4 turns + LLM rewrite of follow-ups **before** retrieval | The search engines don't know the conversation, so "What about carry-forward?" must become a full question first. The history goes to the rewriter as a plain transcript, and the result must be a question: given real chat turns, `qwen2.5:3b` sometimes *answered* instead of rewriting. If the rewrite is unusable, the previous question plus the follow-up are searched together. The course's `InMemoryChatMessageHistory` was deprecated in langchain-core 1.6.4, so messages are kept in a plain list. |
| "Not found" threshold | Reranker score −6.0 (vector-only mode: cosine 0.60) | **Measured** on the evaluation questions: genuine questions scored −5.3 and above; all five off-topic ones −8.4 and below (cricket −11.0, weather −9.8, share price −9.6, dress code −8.4, CEO salary −8.4), so they never reach the LLM. If a question slips past the gate anyway, the grounding prompt still refuses it. With this embedding model even off-topic questions reach cosine 0.46–0.69, so the course's 0.35 would let everything through. |
| Citations | Computed from the excerpt numbers `[n]` the LLM cites, checked against the real context, and verified by word overlap | Sources can never be invented. Each excerpt gets a *support* score (the answer's words and figures it contains, rarer words counting more, like the course's TF-IDF citation engine). If the cited excerpts score below half of the best-supported one, the citation moves there. In testing, the 3B model cited the FAQ for an answer about PassVault, and the Handbook for the Leave Policy's carry-forward rule; both are now corrected. |
| Grounding prompt | Strict rules + one worked example + exact "not found" sentence (which the user never sees: it is replaced by a reply explaining what the assistant can answer) | Small local models follow an example more reliably than rules alone. Two rules were added after evaluation: give *all* the related rules an excerpt lists, and apply the rule that fits the person ("my wife had a baby" means paternity leave). |
| Default LLM | `qwen2.5:3b` via Ollama | **Measured**: 27/33 vs 24/33 for `llama3.2:3b` on the same questions, at the same speed. `mistral` 7B answered best in a spot check but took ~2 minutes per answer on CPU. |
| LLM picker | A list of usable models only, inside the input box; keys stay in `.env` | One factory builds every provider through LangChain's common interface, so switching mid-conversation needs no other change. Only usable options are listed, so the user can't pick a model that fails. |
| Small talk | Rule-based detection (`intents.py`) answered instantly, before any search | Greetings and thanks have nothing to look up. Sending "Hi" through the pipeline took 20–30 s and the rewriter even turned it into the previous question. Only whole messages count ("Hi, how many leave days…?" is a real question). Stretched spellings and short forms count too ("hii", "heyyy", "hlo", "gm", "thanx"). Small talk isn't added to memory, so follow-ups still refer to the last real question. As a safety net, a 1–3 word message that finds nothing gets a "please rephrase" reply with examples instead of "not found". |
| Speed | Skip the follow-up rewrite when the question is already complete; warm the models up at start-up; keep the Ollama model loaded (`keep_alive`) | The rewrite is an extra LLM call (5–10 s) only needed for references like "it" or "what about…". Loading models on the first question made it the slowest one. Real questions now take ~8–17 s on CPU, streamed. |
| Chat history | One JSON file per chat, written atomically, deleted after `CHAT_HISTORY_DAYS` | Simple, readable, no database server. Reopening a chat restores its memory. Saving can never break answering (errors are only logged). |
| Streaming UI | Pipeline split into `prepare` → `stream_answer` → `finalize`; `st.status` + `st.write_stream` | A CPU answer takes 15–30 s; showing each step live and streaming the words makes the wait feel short. `ask()` runs the same parts in one call for the command line and the evaluation. |

## Limitations and future improvements

- **Small local LLMs are imperfect.** On a laptop CPU a 3B model takes ~15–30 s per answer (streamed, so the first words appear sooner) and sometimes misses part of a multi-part answer. A 7B model answers better but took ~2 minutes per answer in our tests. Gemini or OpenAI are fast alternatives.
- **PDF parsing** assumes text-based PDFs: no OCR for scanned files, and tables are read as plain text. Section splitting relies on numbered headings; other PDFs fall back to one part per page.
- **The BM25 index** is rebuilt in memory when the app starts. That is fine for hundreds of documents; a search engine (OpenSearch, or a vector DB with sparse vectors) would be needed for millions.
- **Chat history** is saved as plain JSON on the machine running the app, with no login, so anyone using the app sees every saved chat. Set `CHAT_HISTORY_DAYS=0` to switch it off.
- **Small-talk detection** is rule-based. It handles common variants ("hii", "heyyy", "hlo", "thanx"), but unusual phrasings fall through to the normal pipeline. If such a short message finds nothing, the reply is "Sorry, I didn't quite catch that…" with example questions, not the HR "not found" line.
- **No authentication** or per-document access control.
- **FAISS wrapper:** it comes from `langchain-community`, which is being sunset. It is pinned; `langchain-chroma` is the migration path.
- **Future work:**
  - streaming answers;
  - a feedback button and LangSmith tracing;
  - SSO with permission-filtered retrieval;
  - scheduled ingestion with OCR;
  - evaluation in CI with an LLM-as-judge faithfulness score;
  - a FastAPI back-end for other front-ends.

## Troubleshooting

| Problem | Solution |
|---|---|
| "Cannot reach Ollama at http://localhost:11434" | Start Ollama (the app, or `ollama serve`), or set `LLM_PROVIDER=gemini` with a key |
| "The Ollama model '…' is not downloaded" | `ollama pull <model>`, or set `OLLAMA_MODEL` to a model shown by `ollama list` |
| "No documents are indexed yet" | Open **Documents** in the input box and click **Ingest / Re-index documents**, or run `python -m app.ingest` |
| A file is listed under `failed` | The reason is shown; scanned PDFs need OCR first; re-save corrupt files |
| First answer is slow | Models load on first use (~10–30 s); later answers are faster |
| pip downloads huge CUDA packages on Linux | Install CPU torch first: `pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| `ModuleNotFoundError: app` | Run commands from the project root with the virtualenv activated |
| Changed `EMBEDDING_MODEL` or `CHUNK_SIZE` | Nothing to do: the next ingest detects it and rebuilds the index |
| Hugging Face download fails | Check the internet connection; models are cached after the first download |
| Answers ignore the latest document edits | Run ingestion again (it re-indexes only changed files) |

Logs are written to `logs/app.log`.
