# AI in Finance — Assessment Guide (step by step)

**Task:** a three-agent LLM system that forecasts, each quarter from Q1 2023 to Q2 2026, whether US inflation will be **higher or lower next quarter**, plus a 1,200-word essay answering RQ1 and RQ2.
**Due:** Tuesday 15 December 2026, as a ZIP on Moodle. 100% of the module.
**Sources:** `AI_in_Finance_Assessment_Description.pdf` and `AI in Finance.pdf` (module sheet), both in this folder.

**Runtime decisions (v2 of this guide):**
- Machine: Surface Laptop (Snapdragon, 16 GB RAM, CPU only).
- LLMs run locally through **Ollama** (OpenAI-compatible API at `http://localhost:11434/v1`).
- Main model: `llama3.2:3b`. Leakage check: `llama2:7b-chat`.
- **Every stage caches its inputs, saves every output, logs every call and can be resumed** (Section 2A). Cursor must follow Section 2A for all code.

---

## 0. What the markers want (read this first)

| Criterion | Weight | What earns an A |
|---|---|---|
| Data description | 20% | Every source, series, query, date range and transformation stated, **with limitations** |
| Agents & technical | 20% | Clear roles and workflow; clean, reproducible code; logs |
| **Analysis of results** | **50%** | Both RQs answered with evidence, plus a **specific economic** explanation of *why* |
| Clarity | 10% | Clear structure, under 1,200 words, **uses visuals** |

The module sheet states the purpose: *"build agents to assess sentiment towards a particular economic variable… and discuss the impact of different sources on the outcome."* So the central story is **news sentiment vs. official data**.

How the weeks map onto the task:
- **Week 3 (AlphaAgents + AutoGen, Sharpe back-test)** → the system design and the evaluation.
- **Week 2 (FinBERT vs lexicons, RAG, prompt patterns)** → how the agents read the news.
- **Week 1 (data types, revisions, data bias, LLM limits, Shapiro et al. 2017, Loughran-McDonald)** → most of the material for Analysis.
- **Week 4 (CCAF adoption-maturity gap, regulators, measurement)** → the critical part of RQ2 (Learning Outcome 4).

---

## 1. Timeline to the deadline

| When | Do |
|---|---|
| Sun evening | Steps 2–4: setup, Ollama, FRED and Guardian snapshot; Steps 5–7 on 2 test quarters; **start the Llama 2 run overnight** |
| Mon morning | Step 6: full `llama3.2:3b` runs (A and B), about 1 h |
| Mon afternoon | Steps 8–9: back-test, RQ2 table, figures |
| Mon evening | Step 10: essay draft |
| Tue morning | Step 11: edit to ≤1,200 words, build the ZIP, **submit early** |

---

## 2. Project setup

### 2.1 Folder structure
```
AIFinance/
├── README.md                 # how to reproduce (1 page)
├── requirements.txt
├── .env.example              # variable NAMES only, never real keys
├── .gitignore                # .env, .venv/, cache/llm/ (optional)
├── config.yaml               # ALL settings: models, options, queries, dates, caps
├── run_all.py                # runs every stage in order; skips finished stages
├── src/
│   ├── common.py             # config loading, logging setup, atomic writes, hashing
│   ├── llm.py                # the ONLY place that calls the LLM (cache + log + retry)
│   ├── fetch_fred.py         # Step 3 (cached)
│   ├── fetch_guardian.py     # Step 4 (cached, one file per request)
│   ├── build_inputs.py       # freezes the exact inputs each agent sees
│   ├── finbert_score.py      # Step 4.4 (optional cross-check)
│   ├── agents.py             # Step 5: three agents, prompt loading, JSON validation
│   ├── workflow.py           # Step 6: orchestration, configs A/B, resumable
│   ├── leakage_probe.py      # Step 5.4
│   ├── backtest.py           # Step 8: accuracy, baselines, Sharpe
│   └── figures.py            # Step 9
├── prompts/                  # one .txt per agent (+ short variants for llama2)
├── data/
│   ├── raw/                  # verbatim API responses = the data snapshot
│   │   ├── fred/             # CPIAUCSL.json, UNRATE.json, T10YIE.json
│   │   └── guardian/{agent}/{quarter}_p{page}.json
│   ├── processed/            # quarterly.csv, articles_by_quarter.jsonl
│   │   └── agent_inputs/{model_profile}/{quarter}_{agent}.json
│   └── manifest.json         # what was fetched, when, params, sha256, counts
├── cache/llm/{hash}.json     # every LLM response, keyed by the exact request
├── outputs/{run_id}/         # every agent output (see 2A.4)
├── logs/{run_id}/            # run.log, calls.jsonl, failures.jsonl, run_manifest.json
├── results/{run_id}/         # forecasts.csv, metrics.csv, rq2_table.csv, figures/
└── essay/
```

### 2.2 Environment
```bash
python -m venv .venv
.venv\Scripts\activate
pip install pandas numpy requests python-dotenv pyyaml matplotlib scipy openai tqdm
# optional: pip install transformers torch   (FinBERT; may be awkward on Windows ARM)
pip freeze > requirements.txt
```
On Windows ARM, if a package will not install, use the native ARM64 Python from python.org. If it still fails, drop the optional FinBERT step or call FinBERT through the Hugging Face Inference API.

`.env` (never submitted, never committed):
```
FRED_API_KEY=...
GUARDIAN_API_KEY=...
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama            # Ollama ignores it; the openai client needs a value
HF_TOKEN=...                  # only if using the HF fallback
```

### 2.3 Ollama and models (done by you, about 15 minutes)
1. Install Ollama from ollama.com/download. The Windows installer is native ARM64 and runs on the CPU.
2. Set a Windows user environment variable `OLLAMA_CONTEXT_LENGTH=8192`, then restart Ollama. Ollama's OpenAI-compatible endpoint uses this as the context size, and the default is smaller. **Input beyond the context length is cut off without warning.**
3. Set the environment variable `OLLAMA_MAX_LOADED_MODELS=1` (16 GB RAM: one model at a time).
4. Pull the models:
   ```
   ollama pull llama3.2:3b       # ~2 GB  main model, cutoff ~end-2023 (check model card)
   ollama pull llama2:7b-chat    # ~3.8 GB q4_0, leakage check, pretraining cutoff ~Sept 2022
   ```
5. Speed test: `ollama run llama3.2:3b --verbose "Say OK"` and record the tokens/s in `logs/hardware.txt`.
6. Laptop: plugged in, Windows power mode **Best performance**, sleep off during runs, heavy apps closed.

| Model profile | Model | Used for | Input caps (per agent per quarter) | `max_tokens` |
|---|---|---|---|---|
| `main` | `llama3.2:3b` | Configurations A and B, with debate | 15 articles; headline + trailText + first 150 words | 400 |
| `clean` | `llama2:7b-chat` | Configuration A only, no debate | 8 articles; headline + trailText only (4k context) | 150 |
| `big` (optional) | `llama3.1:8b` | Only if time allows | as `main` | 400 |

Optional fallback for the clean check: FinBERT (`ProsusAI/finbert`) tone scores on the same headlines.

### 2.4 `config.yaml` (single source of truth; nothing hard-coded in scripts)
```yaml
period: {first_quarter: 2023Q1, last_quarter: 2026Q2, fetch_start: 2021-10-01}
fred_series: [CPIAUCSL, UNRATE, T10YIE]
guardian:
  page_size: 50
  max_pages: 2
  sleep_seconds: 1
  sections: [business, us-news, world, money]
  queries:
    inflation: '(inflation OR "consumer prices" OR CPI OR "cost of living") AND (US OR "United States" OR "Federal Reserve" OR Fed)'
    unemployment: '(unemployment OR jobless OR "jobs report" OR payrolls OR "labor market" OR "labour market" OR layoffs OR hiring) AND (US OR "United States" OR "Federal Reserve")'
llm:
  base_url_env: LLM_BASE_URL
  temperature: 0
  seed: 42
  request_timeout_s: 600
  max_retries: 3
profiles:
  main:  {model: "llama3.2:3b",    max_articles: 15, body_words: 150, max_tokens: 400, debate: true,  configs: [A, B]}
  clean: {model: "llama2:7b-chat", max_articles: 8,  body_words: 0,   max_tokens: 150, debate: false, configs: [A], prompt_variant: short}
  big:   {model: "llama3.1:8b",    max_articles: 15, body_words: 150, max_tokens: 400, debate: true,  configs: [A, B]}
```

### 2.5 Fix these settings for reproducibility
- `temperature = 0` and `seed = 42` on every call.
- Record the model **name and digest** (`ollama list` shows it) in the run manifest.
- Ask for **JSON output** from every agent (`response_format={"type": "json_object"}`) and validate it against a schema. Section 2A.5 covers what happens on failure.

### 2.6 Optional: run in a Cursor Cloud Agent
Only do this **after** the code works locally on 2 quarters.
1. Push the project to a **private** GitHub repo. `.env` must be in `.gitignore`.
2. Add `FRED_API_KEY` and `GUARDIAN_API_KEY` as secrets in the Cursor dashboard (Cloud Agents).
3. Install step for the agent: install Ollama (Linux script) and `ollama pull` both models.
4. Prompt: *"Run `python run_all.py --profile main`, then `--profile clean`. After each stage, commit `data/`, `outputs/`, `logs/` and `results/` to this branch."*
5. On the Surface, `git pull` to get the results.

The VM is deleted after it goes idle, so **anything not committed is lost**. It is probably CPU-only, so not much faster than the Surface. Check Cursor usage costs first. If it causes trouble for more than 30 minutes, run locally instead.

---

## 2A. Run rules: logging, saving, caching and resuming (Cursor must follow these)

These rules make the project **reproducible** (20% of the mark), make the required logs complete, and mean a crash, a sleeping laptop or Ctrl+C never loses work.

### 2A.1 Stage pipeline: each stage reads files and writes files
```
fetch_fred → fetch_guardian → build_inputs → leakage_probe → run_sentiment
           → run_fundamentals (A, B) → backtest → figures
```
- Each stage is a function that **only** reads the previous stage's files from disk and writes its own.
- `run_all.py --profile main` runs the stages in order. A stage whose outputs already exist and are valid is **skipped** (printed as `SKIP`).
- Flags on every script:
  - `--profile main|clean|big`
  - `--run-id NAME` (default `{profile}_{YYYYMMDD}`)
  - `--quarters 2023Q1,2025Q2` (testing subset)
  - `--refresh` (ignore caches for this stage only)
  - `--dry-run` (build and save prompts, no LLM calls)
  - `--stage NAME` (run one stage)

### 2A.2 Data: fetch once, then always use the snapshot
- **FRED:** save the verbatim JSON per series to `data/raw/fred/{series}.json`. If the file exists, load it and do not call the API (unless `--refresh`).
- **Guardian:** one file per request, `data/raw/guardian/{agent}/{quarter}_p{page}.json`, saved verbatim. If it exists, skip the request. This makes the fetch **resumable halfway**, e.g. after a rate-limit error.
- **Never write an API key into a saved URL or file.** Strip `api_key` and `api-key` from logged URLs.
- `data/manifest.json` gets one entry per raw file:
  ```json
  {"file": "data/raw/guardian/inflation/2024Q3_p1.json", "source": "guardian",
   "params": {"q": "...", "from-date": "2024-07-01", "to-date": "2024-09-30", "page": 1},
   "fetched_at": "2026-12-13T19:02:11Z", "sha256": "...", "n_results": 50, "total_available": 312}
  ```
- `build_inputs.py` applies the US filter and caps from the profile. It writes the **exact text each agent will see** to `data/processed/agent_inputs/{profile}/{quarter}_{agent}.json` (article ids, dates, urls, the truncated text, counts before and after filtering). Agents read **only** these files. This is the proof that there is no leakage, and it goes in the ZIP.
- `quarterly.csv` is built from the raw FRED files only. Re-running gives identical output.

### 2A.3 One LLM gateway: `src/llm.py`
Every LLM call in the project goes through one function:
```python
def call_llm(profile, agent, quarter, config_name, messages, max_tokens, run_id) -> dict:
    key = sha256(json.dumps({"model": model, "messages": messages, "temperature": 0,
                             "seed": 42, "max_tokens": max_tokens}, sort_keys=True))
    if cache/llm/{key}.json exists and not refresh: return cached (log it as cache_hit=True)
    resp = client.chat.completions.create(model=model, messages=messages, temperature=0,
               seed=42, max_tokens=max_tokens, response_format={"type": "json_object"})
    save raw response to cache/llm/{key}.json (atomic write)
    append one line to logs/{run_id}/calls.jsonl
    return response
```
Client: `OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"])`. This is Ollama's OpenAI-compatible endpoint, which satisfies the brief.

Each `calls.jsonl` line (append-only, one per attempt, including failures):
```json
{"ts": "...", "run_id": "main_20261214", "profile": "main", "model": "llama3.2:3b",
 "model_digest": "...", "stage": "run_sentiment", "config": "shared|A|B", "quarter": "2024Q3",
 "agent": "inflation_sentiment|unemployment_sentiment|economic_fundamentals|debate_*",
 "attempt": 1, "cache_key": "...", "cache_hit": false, "prompt_file": "prompts/inflation_v1.txt",
 "prompt_sha256": "...", "input_file": "data/processed/agent_inputs/main/2024Q3_inflation.json",
 "messages": [...], "raw_output": "...", "parsed_output": {...}, "parse_ok": true,
 "schema_errors": [], "prompt_tokens": 2310, "completion_tokens": 212, "latency_s": 27.4,
 "error": null}
```
Logging the full `messages` makes every call auditable and replayable. The file gets large; that's fine.

### 2A.4 Saving every output (and what "done" means)
```
outputs/{run_id}/
  sentiment/{quarter}/inflation_sentiment.json        # shared by configs A and B
  sentiment/{quarter}/unemployment_sentiment.json
  config_A/{quarter}/fundamentals_draft.json
  config_A/{quarter}/debate_inflation.json            # if debate on
  config_A/{quarter}/debate_unemployment.json
  config_A/{quarter}/final.json                       # forecast + allocation
  config_B/{quarter}/... (same files)
```
- Each output file contains the parsed JSON **plus** metadata: model, digest, prompt file and sha, cache key, input file, timestamp, and the `calls.jsonl` line reference.
- **Atomic writes:** write `file.json.tmp`, then `os.replace()` to the final name. A half-written file can never look finished.
- A quarter is **done** for a configuration when `final.json` exists, parses, and passes the schema. Sentiment outputs are computed **once** per quarter and reused by both configurations (saves ~40% of calls).
- Results (`forecasts.csv`, `metrics.csv`, `rq2_table.csv`, figures) are **always regenerated from `outputs/`**, never kept only in memory. `backtest.py` can be re-run any time in seconds.

### 2A.5 Resuming, retries and failures
- On start, `workflow.py` scans `outputs/{run_id}/` and prints for example: `Done 9/14 (A), 6/14 (B). Resuming at 2025Q2.` It then processes only the missing quarters.
- Interrupted mid-quarter? Already-finished agent files are reused, and cached LLM calls return instantly. Nothing is computed twice.
- **Connection errors or timeouts** (Ollama busy or laptop slept): retry up to 3 times with backoff (10 s, 30 s, 60 s).
- **Invalid JSON or schema failure:** one repair attempt with the same messages plus *"Your previous reply was not valid JSON matching the schema. Return only the JSON object."* If it still fails, write `failures.jsonl` (quarter, agent, error, raw output), continue with the next quarter, and **do not** write `final.json` for that quarter. The next run retries only the failures.
- After a run: print and log a summary (done, failed, cache hits, total LLM time, mean latency, an ETA during the run). Never hide failures: report the failure count in the essay if any remain.
- Ctrl+C is safe: catch `KeyboardInterrupt`, write the summary, exit.

### 2A.6 Run manifest and human-readable log
- `logs/{run_id}/run_manifest.json` (written at start, updated at end):
  ```json
  {"run_id": "...", "profile": "main", "started": "...", "finished": "...",
   "git_commit": "... or null", "config_yaml_sha256": "...", "config_snapshot": {...},
   "models": {"llama3.2:3b": "<digest from ollama list>"}, "ollama_version": "...",
   "python": "3.x", "packages": {...}, "machine": "Surface Laptop, Snapdragon, 16GB, CPU",
   "prompt_files": {"prompts/inflation_v1.txt": "<sha256>", "...": "..."},
   "data_manifest_sha256": "...", "counts": {"quarters_done_A": 14, "quarters_done_B": 14, "failures": 0}}
  ```
- `logs/{run_id}/run.log`: Python `logging`, INFO to the console, DEBUG to file, with timestamps. One line per stage start and end, per quarter, per skip, per retry.
- **Prompts are versioned:** `prompts/inflation_v1.txt`, etc. If you change a prompt, bump the version (`_v2`). The new hash means new cache keys automatically, and old outputs stay traceable. Use a new `--run-id` for a new prompt version.

### 2A.7 Acceptance tests (run before the full experiment)
1. `python run_all.py --profile main --quarters 2023Q1,2025Q2`, then inspect every file it produced.
2. Run the **same command again**: it must finish in seconds with every stage showing SKIP or cache_hit=True. This proves resumability.
3. Kill it with Ctrl+C mid-quarter, re-run: it must continue where it stopped.
4. `--dry-run` on one quarter: open the saved prompts and confirm the combined agent sees no t+1 data.
5. Search the repo for keys: `findstr /S /I /C:"api_key=" /C:"api-key=" *.json *.py *.jsonl *.log` must return nothing.

---

## 3. FRED data (CPIAUCSL, UNRATE)

### 3.1 Fetch
Pull from **2021-10-01**, so YoY rates exist for Q1 2023 and one lag before it, through the latest available month.
```
https://api.stlouisfed.org/fred/series/observations
  ?series_id=CPIAUCSL&api_key=KEY&file_type=json
  &observation_start=2021-10-01
```
Same call for `UNRATE` and `T10YIE` (needed for the Sharpe step). Save the verbatim JSON to `data/raw/fred/` and register it in `data/manifest.json`. Cache rule: if the file exists, don't call the API (Section 2A.2).

### 3.2 Quarterly averages (required by the brief)
Average the three monthly values per quarter yourself in pandas: `df.resample("QS").mean()`. FRED's `frequency=q&aggregation_method=avg` works too, but doing it yourself is more transparent.

### 3.3 Define inflation and the target (say this explicitly in the essay)
- `CPI_q` is the quarterly average index.
- **Inflation rate (primary):** `pi_t = 100 * (CPI_q[t] / CPI_q[t-4] - 1)`, i.e. YoY.
- **Target:** `y_t = 1 if pi_{t+1} > pi_t else 0` (inflation is "higher next quarter").
- Robustness (optional, one sentence in the essay): repeat with QoQ annualised inflation `400*ln(CPI_q[t]/CPI_q[t-1])`. It is noisier, and the direction often flips.
- Unemployment features: `u_t` (quarterly average UNRATE) and `du_t = u_t - u_{t-1}`.

**Number of forecasts:** quarters Q1 2023–Q2 2026 = **14 forecasts**. Q2 2026 needs Q3 2026 CPI (Jul–Sep), which was published in October 2026, so all 14 can be scored. Check that the Q3 2026 row exists before running.

### 3.4 Information-set rule (what the agent may see at quarter t)
The forecast for "t+1 vs t" is made at the **end of quarter t**. The agent sees `pi_t`, `pi_{t-1}`, the last 3 monthly YoY readings, `u_t` and `du_t`, and nothing after t.
> Limitation to note: the September CPI print is only published in mid-October, and FRED data are **revised** (Week 1: fundamental data are "subject to backfilling/restating"). With more time you would use ALFRED real-time vintages (`realtime_start`/`realtime_end`). Mention this in Data and Conclusion; it is an easy, credible limitation.

Save `data/processed/quarterly.csv` with columns: `quarter, cpi_avg, pi_yoy, pi_next, target_up, unrate_avg, d_unrate`.

---

## 4. Guardian news data

### 4.1 Endpoint
```
https://content.guardianapis.com/search
  ?q=<QUERY>
  &from-date=YYYY-MM-DD&to-date=YYYY-MM-DD      # each quarter's dates
  &show-fields=headline,trailText,bodyText,byline
  &order-by=relevance&page-size=50&page=1
  &api-key=KEY
```
The `q` parameter supports `AND`, `OR`, `NOT` and quoted phrases.

### 4.2 Two queries (one per sentiment agent)
- **Inflation agent:**
  `(inflation OR "consumer prices" OR CPI OR "cost of living") AND (US OR "United States" OR "Federal Reserve" OR Fed)`
- **Unemployment agent:**
  `(unemployment OR jobless OR "jobs report" OR payrolls OR "labor market" OR "labour market" OR layoffs OR hiring) AND (US OR "United States" OR "Federal Reserve")`

US filter, to reduce the UK bias: keep articles whose `sectionId` is in {`business`, `us-news`, `world`, `money`} **and** whose text mentions a US marker (US, America, Fed, Powell, BLS, Wall Street). Log how many you dropped; this is data-description material.

### 4.3 Sampling per quarter
- Fetch up to 2 pages × 50 results per agent per quarter, saved verbatim, one file per request (Section 2A.2).
- `build_inputs.py` filters and then caps per **model profile** (Section 2.3): `main` gets 15 articles (headline, trailText, first 150 words); `clean` (Llama 2) gets 8 articles (headline and trailText only). Same ranking (Guardian relevance order), so both models see the same top articles.
- Record per quarter: number retrieved, number available (`total`), number kept after the US filter, date range. A quarter with very few articles is a limitation to discuss.
- `data/processed/articles_by_quarter.jsonl` (id, quarter, agent, date, url, section, headline, text) and `agent_inputs/` together with `data/raw/` **are your data snapshot for the ZIP.**
- Respect rate limits: sleep 1 s between calls. On HTTP 429, wait 60 s and retry. Already-saved pages are never re-fetched.

### 4.4 Optional cross-check: FinBERT (covers Week 2 / Learning Outcome 2)
Score every headline with `ProsusAI/finbert` and compute the quarterly mean of (positive − negative). Use it only as a **benchmark** next to the LLM signal (correlation in one line of Results). It strengthens Learning Outcome 2 at little cost.
> Week 1/2 point for Analysis: FinBERT and lexicons score *tone*, not *direction of inflation*. "Inflation falls" reads negative to a naive lexicon, but it means falling inflation pressure (Loughran & McDonald 2011). The LLM prompt must ask for **inflation pressure direction**, not "positive/negative".

---

## 5. The three agents

This mirrors AlphaAgents (Week 3): specialised agents → structured signals → a decision agent. Put each prompt in `prompts/*_v1.txt`; they are submitted. Create a **`_short` variant** of each prompt for Llama 2 (`clean` profile): no sub-question step, one-sentence rationale, the same JSON keys. Small models drift from formats, so validate every output against a schema (pydantic or a plain dict check) and clip numbers to their stated ranges.

### 5.1 Inflation Sentiment Agent
Input: that quarter's inflation articles (numbered, with dates).
Prompt (Persona + Cognitive Verifier patterns, White et al. 2023):
```
You are a macroeconomic news analyst at a central bank. The current date is
the last day of {QUARTER}. Use ONLY the articles provided below; do not use
any knowledge of data released after this date.

Task: judge what US news coverage implies about the DIRECTION of US consumer
price inflation over the NEXT quarter.
Before answering, list the 3-5 sub-questions you need to answer (e.g. are
price pressures described as rising or easing? energy/food/shelter? Fed
stance? tariffs/supply shocks?) and answer each from the articles.

Return JSON only:
{"quarter": "...",
 "inflation_pressure": float in [-1, 1],   // -1 strongly easing, +1 strongly rising
 "direction": "up" | "down",
 "confidence": float in [0, 1],
 "key_drivers": ["...", "..."],
 "evidence_article_ids": [..],
 "rationale": "<=80 words"}
```

### 5.2 Unemployment Sentiment Agent
Same structure. Its task: judge **labour-market tightness** and what it implies for wage and price pressure.
```
"labour_tightness": float in [-1, 1],      // -1 loosening fast, +1 tightening
"implied_inflation_pressure": float in [-1, 1],
"direction": "up" | "down", "confidence", "key_drivers", "evidence_article_ids", "rationale"
```
State the economic channel in the prompt: a tight labour market → wage growth → services inflation (Phillips-curve logic). Expect a weak or lagged link; that is an Analysis point.

### 5.3 Economic Fundamentals Agent (the brief also calls it the "Valuation Agent")
Input depends on the configuration (Step 6). Prompt:
```
You are the chief economist making the final call. Date: end of {QUARTER}.
Inputs: [sentiment signals JSON] [FRED data table — combined config only].
Consider inflation persistence, base effects in the YoY rate, the labour
market, and whether news is reacting to past data or anticipating new pressure.
If the sentiment agents disagree with the data, explain which you trust and why.

Return JSON only:
{"quarter": "...", "forecast": "up" | "down", "probability_up": float,
 "weight_on_sentiment": float in [0,1], "weight_on_data": float in [0,1],
 "allocation": "inflation_hedge" | "nominal_duration",
 "rationale": "<=100 words"}
```
The `allocation` field covers the brief's "final allocation" log requirement and feeds the Sharpe back-test.

### 5.4 Look-ahead / leakage control (an important critical point)
The LLM was trained on text that **already describes 2023–2025 inflation**. Mitigate and *measure* this:
1. The prompt says "use ONLY the articles provided" and fixes the date (above).
2. **Leakage probe (`leakage_probe.py`, logged through `llm.py`):** ask each model with no articles: "What was US CPI inflation year-on-year in Q1 2023 / Q3 2023 / Q3 2024 / Q2 2025? Answer with a number or 'unknown'." Save to `outputs/{run_id}/leakage_probe.json`. If it knows, say so in Analysis.
3. **Clean-model check:** run configuration A with `llama2:7b-chat` (profile `clean`, pretraining cutoff about Sept 2022, i.e. before every forecast). Compare its accuracy with `llama3.2:3b` configuration A.
4. **Before vs. after cutoff:** split `llama3.2:3b` accuracy into quarters before and after its training cutoff (about end-2023; check the model card). A drop after the cutoff suggests memory was helping.
5. Optional cite: He et al. (2025), ChronoBERT/ChronoGPT (arXiv:2502.21206), point-in-time LLMs for avoiding look-ahead bias in finance.

---

## 6. Workflow and the two configurations

### 6.1 Collaboration workflow (state it in the essay)
**Hand-off, then one debate round, then the decision** (AlphaAgents-style, kept light):
1. The two Sentiment Agents run independently, in parallel, and output JSON.
2. The Fundamentals Agent drafts a forecast.
3. **Debate round (one turn):** each Sentiment Agent sees the draft and may object in ≤60 words.
4. The Fundamentals Agent issues the final JSON.

**Implementation (recommended): a plain Python orchestrator.** Each agent is a class with a role prompt, an input builder and a JSON schema, and it calls the LLM only through `llm.call_llm()`. The orchestrator runs the hand-off → draft → debate → final sequence per quarter. This makes caching, logging and resuming (Section 2A) straightforward. In the essay, describe it as an AlphaAgents-style workflow and note that AutoGen offers the same pattern as a framework.

Optional, only if time allows: wrap the same three agents in AutoGen `AssistantAgent`s (`autogen-agentchat`, `OpenAIChatCompletionClient` pointed at `http://localhost:11434/v1`, with a `model_info` dict because the model isn't an OpenAI one). **Do not** let AutoGen bypass `llm.py`, or the caching and logging break.

The `clean` profile (Llama 2) skips the debate round: sentiment → final only.

### 6.2 Configurations (run all 14 quarters for each)
| Config | Fundamentals Agent receives |
|---|---|
| **A. Sentiment-only** | Only the two sentiment JSONs. FRED fields removed from the prompt. |
| **B. Combined** | Sentiment JSONs **plus** the FRED table: `pi_t`, `pi_{t-1}`, Δpi, last 3 monthly YoY, `u_t`, `du_t`. |

Also compute these **non-LLM baselines** for context (cheap, and they make the Analysis much stronger):
- **Persistence/momentum:** predict up if `pi_t > pi_{t-1}`, else down.
- **Majority class:** always predict the most common direction in the sample.
- **Rule-based sentiment:** up if `0.6*inflation_pressure + 0.4*implied_inflation_pressure > 0`.

### 6.3 Logging and outputs (required in the ZIP)
Follow **Section 2A** exactly: `calls.jsonl` for every LLM call, `outputs/{run_id}/…` for every agent output, `final.json` with the forecast **and allocation** for every quarter and configuration, plus `run_manifest.json`.
Then `backtest.py` builds `results/{run_id}/forecasts.csv` from `outputs/`: `quarter, profile, config, forecast, prob_up, allocation, actual_up, correct`.

Runs to do, in order:
| run_id | Profile | Configs | Approx. time on the Surface |
|---|---|---|---|
| `main_test` | main | A, B for 2023Q1 and 2025Q2 | 5–10 min |
| `clean_1` | clean (Llama 2) | A | 20–40 min; start it overnight |
| `main_1` | main (Llama 3.2 3B) | A, B | 45–90 min |
| `main_2` (optional) | main, `seed: 7` | A, B | 45–90 min |

If you do `main_2`, report the mean accuracy and the range across runs (LLM run-to-run variance). Use a new run_id for a new seed, because the seed is part of the cache key.

---

## 7. Test before the full run
- Run the acceptance tests in **Section 2A.7** (2 quarters; re-run gives all SKIP; Ctrl+C then resume works; dry-run shows no t+1 data; no keys in files).
- Read the outputs by hand: JSON parses, the evidence IDs exist, the rationale cites the articles and not outside knowledge, and the FRED values in the prompt are correct.
- Note the average seconds per call from `calls.jsonl` and use it to estimate the full run time.
- Then run all 14 quarters: `python run_all.py --profile main --run-id main_1`.

---

## 8. Back-testing (`backtest.py`)

### 8.1 Accuracy (RQ1, required)
For each configuration and each baseline:
- **Accuracy** = correct / 14.
- **Balanced accuracy** (in case up/down is imbalanced).
- **Confusion matrix** (2×2).
- **Binomial test** vs 50%: `scipy.stats.binomtest(k, 14, 0.5)`. With n=14, even 10/14 has p≈0.09. **Say this honestly**: the sample is too small for strong claims.
- Optional: **Brier score** from `prob_up`.

### 8.2 Sharpe ratio (Week 3 / Learning Outcome 3; covers the "final allocation" requirement)
A stylised quarterly strategy built from FRED only:
- Fetch `T10YIE` (10-year breakeven inflation, FRED) and average per quarter.
- Position for t+1: +1 if allocation = `inflation_hedge` (forecast up), −1 otherwise.
- Strategy "return" = position × Δbreakeven(t→t+1) in basis points (a proxy for a long-TIPS / short-nominal trade).
- **Sharpe = mean / std × √4** (annualised). Compute the rolling Sharpe over 4 quarters and plot it.
- State clearly that this is a **stylised proxy** with no transaction costs and n=14.

### 8.3 Output
`results/{run_id}/metrics.csv`, plus a combined `results/metrics_all.csv` across runs:

| model | accuracy | balanced_acc | binom_p | brier | sharpe |
|---|---|---|---|---|---|
| A. Sentiment-only (Llama 3.2 3B) | | | | | |
| B. Combined (Llama 3.2 3B) | | | | | |
| A. Sentiment-only (Llama 2 7B, pre-2023 cutoff) | | | | | |
| Persistence | | | | | — |
| Majority class | | | | | — |
| Rule-based sentiment | | | | | — |
| *Llama 3.2 A/B: accuracy before vs. after its cutoff* | | | | | |

`backtest.py` reads only `outputs/` and `data/processed/`, writes only `results/`, and also saves the calculation details (`backtest_details.csv`: per-quarter position, Δbreakeven, strategy return), so the marker can check the arithmetic.

---

## 9. RQ2 — quarter-by-quarter comparison, and figures

### 9.1 Table (`results/rq2_table.csv`, required)
| quarter | pi_yoy | Δpi (actual this q) | actual next | infl_pressure | labour_tight | A forecast | B forecast | A correct | divergence |
|---|---|---|---|---|---|---|---|---|---|

Divergence measures (pick one main, one backup):
- **Sign divergence:** the sentiment direction ≠ the actual direction of the next change.
- **Magnitude divergence:** `|z(infl_pressure) − z(Δpi_{t+1})|` (standardise both). Rank the quarters by this and name the top 3 in the essay.

### 9.2 Figures (2 maximum, for the clarity mark)
1. **Figure 1:** line chart. YoY CPI inflation (left axis) against the inflation-sentiment score and the labour-tightness score (right axis), Q1 2023–Q2 2026. Shade the quarters where configuration A was wrong.
2. **Figure 2:** bar chart of accuracy, configurations A and B vs. the persistence baseline. Optionally add a small inset with the rolling Sharpe.

### 9.3 Where to look for divergence (hypotheses: **check them against your data, do not assume**)
- **Disinflation in 2023:** prices were still rising (a high **level**), so coverage stayed negative even as the **rate** fell. News describes how prices feel, not the second derivative.
- **Sticky last mile (2024):** "inflation is stubborn" headlines against small movements in YoY. Direction calls near zero change are essentially coin flips.
- **Tariff and policy shocks (2025–26):** loud, forward-looking news about *expected* price effects, with a lag or partial pass-through to CPI. Sentiment may lead or overshoot.
- **Base effects:** YoY inflation can rise or fall mechanically because of what happened 12 months ago. News never talks about this, so sentiment misses it while data-aware agents catch it.
- **Labour-market signal:** unemployment news (layoffs, AI and jobs stories) may not translate into inflation within one quarter. The Phillips curve is flat or lagged.

---

## 10. Writing the essay (≤1,200 words)

### 10.1 Word budget
| Section | Words | Contents |
|---|---|---|
| Context and Goals | ~120 | Inflation drives asset allocation (real returns, duration, TIPS or commodities); why news sentiment might add timely, forward-looking information; Shapiro, Sudhof & Wilson (2017) as precedent; the two RQs. |
| Baseline System Design | ~250 | Three agents and their roles (AlphaAgents mapping); workflow (hand-off + one debate round); LLM and settings; AutoGen; data: FRED series, quarterly averaging, YoY definition, target; Guardian queries, filters, article counts; leakage controls. Small schematic optional. |
| Results | ~230 + Table + Fig 2 | Accuracy table (A, B, baselines, binomial p, Sharpe); a quarter-by-quarter summary with Figure 1; the top 3 divergence quarters. |
| **Analysis** | **~480** | See 10.2. **50% of the mark.** |
| Conclusion | ~100 | Findings in 3 sentences; improvements: ALFRED vintages, more US sources (Reuters, AP, Fed minutes), FinBERT/LM ensemble, a larger sample (monthly), a post-cutoff evaluation window, real asset returns. |

Check whether tables, captions and references count toward the word limit. If unsure, keep the body ≤1,150 words.

### 10.2 Analysis: the economic mechanisms (use the ones your results support)
**RQ1: why one configuration wins.**
- *If combined wins (likely):* inflation is **highly persistent**. Sticky prices, shelter lags, and inertia in expectations make last quarter's data a strong predictor. Sentiment adds noise more than information at a one-quarter horizon. Compare with the persistence baseline: if B ≈ persistence, the LLM is mostly reading the data, and sentiment adds little **marginal** information. Say so; it is an honest and valuable finding.
- *If sentiment-only does well:* check for **leakage** first (Step 5.4). Otherwise, argue news captured **forward-looking shocks** (tariffs, energy) that the backward-looking data could not.
- *If combined does worse than persistence:* the LLM **over-weighted the narrative**. This is the "story beats statistics" failure, or the agents disagreeing and the decision being mis-aggregated.

**RQ2: why sentiment and data diverge.**
1. **Levels vs. rates:** journalists and households react to the price *level* ("prices are still high"), while the target is the *change in the rate*.
2. **News reacts to data:** much inflation coverage is *about the last CPI release*. It is lagging, not leading, which is the opposite of what a forecasting signal needs.
3. **Negativity and salience bias:** bad news gets more coverage, so sentiment is skewed (Shapiro et al. found news sentiment has its own dynamics).
4. **Source bias (Week 1, data gaps by geography and language):** a UK outlet covering US inflation gives thinner, filtered coverage, and article counts vary by quarter.
5. **Measurement mismatch (Week 4):** official CPI is revised and averaged; news captures *perceived* inflation and expectations. Neither is "the truth".
6. **Model risks (Week 1 LLM limits):** hallucination, training recency or look-ahead bias, sensitivity to prompts, run-to-run variance, and tone ≠ direction (Loughran & McDonald).

**Implications for relying on AI-generated sentiment (Learning Outcome 4, Week 4):**
- Use it as a **complement** to official data, never a substitute. It is most useful at turning points and shocks, and least useful in persistent regimes.
- **Governance:** CCAF 2026 shows 81% adoption but only 40% advanced maturity, with regulators at 20%. LLM sentiment signals are opaque and hard to audit, which is a risk if firms use them for allocation faster than supervisors can evaluate them.
- **Herding and reflexivity:** if many firms run similar LLMs on the same news, signals become correlated, which raises systemic risk.
- **Validation:** any sentiment index should be benchmarked against official data before use, as Shapiro et al. benchmarked against surveys. Your project is a small version of that validation.

### 10.3 References to cite (from the module reading list)
AlphaAgents (arXiv:2508.11152); Microsoft AutoGen; Shapiro, Sudhof & Wilson (2017); Loughran & McDonald (2011); Hutto & Gilbert (2014, VADER), if used; ProsusAI FinBERT, if used; White et al. (2023), Prompt Pattern Catalog; De Prado (2018), Ch. 19; CCAF (2026), Global AI in Financial Services Report; Stanford HAI AI Index 2026, Ch. 5. Data: FRED (CPIAUCSL, UNRATE, T10YIE), Guardian Open Platform.

### 10.4 Style checks
- Every claim in Analysis should point to a number, a quarter or a figure from your results.
- Number the figures and tables and refer to them in the text.
- Anonymise the essay: use your Blind Grading Number (BGN) on the cover sheet, not your name, if the module requires it.
- No code in the essay; point to the ZIP for it.

---

## 11. Submission checklist (ZIP on Moodle)

- [ ] `essay/` — the essay (≤1,200 words), with Figures 1–2 and the metrics table
- [ ] `src/`, `run_all.py` — all code; `prompts/` — all agent prompts (v1 and short variants)
- [ ] `data/raw/`, `data/processed/` (including `agent_inputs/`) and `data/manifest.json` — the **snapshot** you actually used
- [ ] `outputs/{run_id}/` — every agent output and `final.json` (forecast + allocation) for every quarter and configuration
- [ ] `logs/{run_id}/` — `calls.jsonl`, `run.log`, `run_manifest.json`, `failures.jsonl` (if any); plus `logs/hardware.txt`
- [ ] `results/` — `forecasts.csv`, `metrics.csv`, `metrics_all.csv`, `rq2_table.csv`, `backtest_details.csv`, figures
- [ ] `cache/llm/` — optional; include it if the ZIP stays small, because it lets the marker replay without running models
- [ ] `README.md` — how to reproduce: install Ollama + `ollama pull` the models → `pip install -r requirements.txt` → copy `.env.example` to `.env` → `python run_all.py --profile main` → `python run_all.py --profile clean`. Note that with the included snapshot and cache, everything re-runs without API calls.
- [ ] `requirements.txt`, `config.yaml`, `.env.example`
- [ ] **No API keys anywhere.** Search before zipping: `findstr /S /I "api_key=" *.*` (Windows) and check that `.env` is excluded.
- [ ] Open the ZIP once after creating it, to confirm it opens and contains everything.
- [ ] Submit on Moodle **before** Tuesday 15 Dec and save the confirmation receipt.

---

## 12. Common pitfalls
- Using the monthly YoY of the last month instead of the **quarterly average** (the brief says average per quarter).
- Letting the combined agent see **t+1 data** (leakage). Double-check the input table for every quarter.
- Asking for "positive/negative sentiment" instead of **inflation direction**.
- Reporting only accuracy. Always compare with the **persistence baseline**; it is the bar that matters economically.
- Analysis that only describes what happened. Every paragraph needs a **"because"** with an economic mechanism.
- Going over 1,200 words: that loses marks under Clarity.
- Ollama silently truncating long prompts: set `OLLAMA_CONTEXT_LENGTH` and compare `prompt_tokens` in `calls.jsonl` with your expected input size.
- Calling the LLM anywhere except `llm.py`: that breaks the cache, the logs and resuming.
- Changing a prompt without bumping its version and the run_id: old and new outputs get mixed.
- Results computed in a notebook cell and never saved: every number in the essay must come from a file in `results/`.
