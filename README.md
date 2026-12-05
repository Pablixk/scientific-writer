<a id="top"></a>

<div align="center">

# Scientific Writer

**Evidence-grounded literature-review papers from a research question: Generate → Critic → Refine**

[![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Version](https://img.shields.io/badge/version-0.1.0%20MVP-blue)](pyproject.toml)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-1C3C3C)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pydantic v2](https://img.shields.io/badge/pydantic-v2-E92063?logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![OpenAI-compatible](https://img.shields.io/badge/LLM-OpenAI--compatible%20API-412991?logo=openai&logoColor=white)](https://platform.openai.com/docs/api-reference)
[![OpenAlex](https://img.shields.io/badge/sources-OpenAlex-F7931E)](https://openalex.org/)
[![Docker](https://img.shields.io/badge/docker-ready-2496ED?logo=docker&logoColor=white)](#running-in-docker)
[![Tests: pytest](https://img.shields.io/badge/tests-pytest%20(offline)-0A9EDC?logo=pytest&logoColor=white)](#tests)
[![Docs: EN | RU](https://img.shields.io/badge/docs-EN%20%7C%20RU-lightgrey)](#ru)

**🌐 Language / Язык:** [**English**](#en) · [Русский](#ru)

</div>

---

<a id="en"></a>

# 🇬🇧 English

The **Generate → Critic → Refine** pipeline writes a **literature-review paper** from a research question, with
verified citations and a separate report on how every claim was checked.

```
question → OpenAlex search (cached) → plan → section generation
         → [logic ∥ methodology ∥ citation check] → reviewer
         → accepted / iteration limit / budget exhausted ? end : refine → critics ...
```

**Scope of v0.1.** Review papers only: no experiments and no "Results" sections (the system must not invent data).
Claims are checked against **abstracts** from OpenAlex, not full texts. PDF ingestion, chunking and pgvector are the
next stage.

## Purpose

Scientific Writer helps researchers, students and analysts get a **well-sourced first draft of a literature review**
on a narrow topic in minutes instead of days. You give it a research question; it finds real papers in OpenAlex,
plans the review, writes it section by section and then checks its own work: independent LLM judges assess logic,
methodology and citations, and every factual claim is verified against the abstract of the paper it cites.

What it is for:

- a quick, structured **overview of the state of the art** on a topic, with a real bibliography;
- a **starting point for your own review**: every claim is marked `supported`, `contradicted` or
  `insufficient_evidence`, so you see at once what to trust and what to re-read in the original;
- an **experiment platform** for LLM-judge pipelines: pluggable judges with their own prompt, model and endpoint,
  token budgets and a reproducible, offline-testable workflow.

What it is **not** for: original research or experimental papers (it never invents data or "own results"), and it
does not replace reading the sources. Claims are checked against abstracts only, so the output is a draft to be
reviewed by a human, not a publishable manuscript.

## Contents

1. [Quick start](#quick-start)
2. [Running in Docker](#running-in-docker)
3. [Configuration (.env)](#configuration-env)
4. [Configuring judges](#configuring-judges)
5. [OpenAlex and the API key](#openalex-and-the-api-key)
6. [Output language](#output-language)
7. [Architecture](#architecture)
8. [LangGraph graph](#langgraph-graph)
9. [Prompts](#prompts)
10. [How the main risks are addressed](#how-the-main-risks-are-addressed)
11. [Troubleshooting](#troubleshooting)
12. [HTTP API](#http-api)
13. [Tests](#tests)
14. [Limitations](#limitations)

## Quick start

Python 3.13 is required.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt   # dependencies; or pip install -e ".[dev]" (same + installs the app package)
copy .env.example .env            # then set LLM_BASE_URL / LLM_API_KEY / LLM_MODEL

uvicorn app.main:app --reload     # API on :8000
streamlit run ui.py               # UI (in a second terminal)

# or without the UI:
python -m app.cli "How do adaptive learning rates affect grokking in small Transformers?" -o paper.md
pytest
```

The CLI creates two files: `paper.md` (the paper) and `paper.report.md` (the claim-verification report).

## Running in Docker

Docker Desktop (or Docker Engine) must be installed and running. First create a local settings file from the
template and fill in the LLM and OpenAlex parameters:

```bash
copy .env.example .env       # Windows PowerShell
# cp .env.example .env       # Linux/macOS
```

Build the image and start the container from the project root:

```bash
docker build -t scientific-writer .
docker run --rm -p 8501:8501 --env-file .env scientific-writer
```

Open <http://localhost:8501>. The Dockerfile runs the Streamlit UI and the API in one container; the UI talks to the
API at the internal address `127.0.0.1:8000`. Settings from `.env` are passed to the container at start-up and are
not baked into the image. Press `Ctrl+C` to stop the app.

## Configuration (.env)

All parameters are read from environment variables or `.env` (template: `.env.example`). Field definitions are in
`app/config.py`.

| Variable | Default | Purpose |
|---|---|---|
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | OpenAI, —, `gpt-4o-mini` | Generator: any OpenAI-compatible endpoint |
| `LLM_TEMPERATURE`, `LLM_TIMEOUT_S` | `0.4`, `120` | Generator parameters |
| `LLM_JSON_MODE` | `true` | Send `response_format={"type":"json_object"}` (turn off if the server does not support it) |
| `LLM_MAX_TOKENS_PARAM` | `max_tokens` | For new OpenAI models (o-series, gpt-5) use `max_completion_tokens` |
| `LLM_EXTRA_BODY` | `{}` | JSON merged into every request body, e.g. to switch thinking off: `{"chat_template_kwargs": {"enable_thinking": false}}` (the exact field depends on the provider). Judges on the same endpoint inherit it; judges on another one do not, unless `JUDGES__<NAME>__EXTRA_BODY` is set |
| `JUDGE_BASE_URL`, `JUDGE_API_KEY`, `JUDGE_MODEL`, `JUDGE_TEMPERATURE` | as generator, `0.0` | Shared values for **all four** judges: one group moves every judge to another model or provider (see [Configuring judges](#configuring-judges)) |
| `JUDGES__<NAME>__BASE_URL`, `__MODEL`, `__API_KEY`, `__TEMPERATURE`, `__MAX_TOKENS`, `__PROMPT_PATH`, `__EXTRA_BODY` | — | Override for a single judge (`LOGIC`, `METHODOLOGY`, `VERIFIER`, `REVIEWER`); full names, defaults and examples are in [Configuring judges](#configuring-judges) |
| `OUTPUT_LANGUAGE` | `English` | Language of the paper and of the judges' free-text feedback |
| `REFERENCES_HEADING` | auto | Heading of the bibliography |
| `MAX_TOTAL_TOKENS_PER_RUN` | `300000` | Token limit per run (generator + all judges) |
| `MAX_COMPLETION_TOKENS_PER_CALL` | `8000` | Token limit of one answer |
| `OPENALEX_API_KEY` | — | Free OpenAlex key (see [OpenAlex](#openalex-and-the-api-key)). Works without it, but with a very small daily budget |
| `OPENALEX_CACHE_PATH`, `OPENALEX_CACHE_TTL_S` | `.cache/openalex.sqlite`, 7 days | OpenAlex response cache |
| `MAX_ITERATIONS` | `3` | Maximum number of review rounds |
| `MAX_PAPERS` | `20` | How many papers to take from the search |
| `ACCEPT_SCORE` | `8.0` | Minimum overall reviewer score to accept |
| `MIN_SUPPORTED_RATIO` | `0.8` | Minimum share of supported claims to accept |
| `VERIFIER_MIN_CONFIDENCE` | `0.7` | Verifier confidence threshold |
| `MAX_VERIFICATIONS_PER_ITERATION` | `60` | Limit of claim–paper checks per iteration |
| `LLM_CONCURRENCY` | `5` | Parallel LLM calls (sections, checks) |

Example: generator on one model, judges on another (reduces self-preference bias), reviewer with its own prompt:

```env
LLM_MODEL=gpt-4o-mini
JUDGE_BASE_URL=https://my-gateway/v1    # all judges on another provider
JUDGE_MODEL=claude-sonnet-5-5
JUDGE_API_KEY=...
JUDGES__REVIEWER__PROMPT_PATH=C:/prompts/my_reviewer.md
```

## Configuring judges

Judges (critics, verifier, reviewer) are configured separately from the generator. Names: `logic`, `methodology`,
`verifier`, `reviewer`; in variables they are upper-case: `JUDGES__LOGIC__...`, `JUDGES__METHODOLOGY__...`,
`JUDGES__VERIFIER__...`, `JUDGES__REVIEWER__...`. **Every judge accepts the same fields:**

| Variable (shown for `VERIFIER`) | What it sets | Falls back to |
|---|---|---|
| `JUDGES__VERIFIER__BASE_URL` | OpenAI-compatible API endpoint | `JUDGE_BASE_URL` → `LLM_BASE_URL` |
| `JUDGES__VERIFIER__MODEL` | Model name | `JUDGE_MODEL` → `LLM_MODEL` |
| `JUDGES__VERIFIER__API_KEY` | API key | `JUDGE_API_KEY` → `LLM_API_KEY` |
| `JUDGES__VERIFIER__TEMPERATURE` | Temperature | `JUDGE_TEMPERATURE` (default `0.0`) |
| `JUDGES__VERIFIER__MAX_TOKENS` | Answer token limit of this judge (cannot exceed `MAX_COMPLETION_TOKENS_PER_CALL`) | `MAX_COMPLETION_TOKENS_PER_CALL` |
| `JUDGES__VERIFIER__PROMPT_PATH` | Own system-prompt file instead of the built-in one (it needs `{{OUTPUT_LANGUAGE}}`) | built-in `app/prompts/<judge>.md` |
| `JUDGES__VERIFIER__EXTRA_BODY` | JSON merged into the request body | `LLM_EXTRA_BODY`, but only if the judge is on the same `BASE_URL` as the generator |

The other judges have the same fields: `JUDGES__LOGIC__BASE_URL`, `JUDGES__METHODOLOGY__MODEL`,
`JUDGES__REVIEWER__API_KEY`, and so on. Shared values for **all four** judges at once: `JUDGE_BASE_URL`,
`JUDGE_MODEL`, `JUDGE_API_KEY`, `JUDGE_TEMPERATURE`.

Priority for every field:

```
JUDGES__<NAME>__<FIELD>   >   JUDGE_<FIELD> (shared by all judges)   >   generator settings (LLM_*)
```

### Examples (`.env`)

```env
# 1. All judges on another provider: one block (BASE_URL, MODEL and API_KEY are given together)
JUDGE_BASE_URL=https://other-provider/v1
JUDGE_MODEL=judge-model
JUDGE_API_KEY=...

# 2. Only the verifier on local Ollama, other judges use the generator's model
JUDGES__VERIFIER__BASE_URL=http://localhost:11434/v1
JUDGES__VERIFIER__MODEL=qwen2.5:14b
JUDGES__VERIFIER__API_KEY=ollama

# 3. Verifier and reviewer on different providers at the same time
JUDGES__VERIFIER__BASE_URL=http://localhost:11434/v1
JUDGES__VERIFIER__MODEL=qwen2.5:14b
JUDGES__VERIFIER__API_KEY=ollama
JUDGES__REVIEWER__BASE_URL=https://api.other-provider.com/v1
JUDGES__REVIEWER__MODEL=big-reviewer-model
JUDGES__REVIEWER__API_KEY=...

# 4. Same provider as the generator, but a cheaper model for the verifier (no BASE_URL or key needed)
JUDGES__VERIFIER__MODEL=some-cheaper-model

# 5. One shared model for all judges, a different one for the reviewer (JUDGES__REVIEWER__MODEL wins)
JUDGE_MODEL=shared-judge-model
JUDGES__REVIEWER__MODEL=strong-reviewer-model

# 6. Other settings of a single judge
JUDGES__REVIEWER__PROMPT_PATH=C:/prompts/my_reviewer.md
JUDGES__REVIEWER__TEMPERATURE=0.0
JUDGES__LOGIC__MAX_TOKENS=4000
```

Examples 2 and 3 can be combined: every judge has its own set of values.

### Start-up checks

Instead of silently misbehaving, the app refuses to start and names the variables to fix when:

- a judge points to another `BASE_URL` but has no `MODEL` and/or `API_KEY` of its own (in `JUDGES__<NAME>__*` or
  `JUDGE_*`); otherwise the generator's model name and key would be sent to a foreign server;
- `JUDGES__<NAME>__*` contains an unknown judge name (e.g. the typo `REVIWER`).

If a judge's `BASE_URL` equals `LLM_BASE_URL`, model and key can be omitted; they are inherited. If a judge ends up
on the same model as the generator, a warning about self-preference bias is logged. The settings that are actually in
effect are printed in the first `settings: ...` line at start-up.

## OpenAlex and the API key

Since February 2026 OpenAlex uses **API keys**: the old "polite pool" via the `mailto` parameter is retired and the
parameter is ignored ([documentation](https://help.openalex.org/api/deprecations/)).

1. Get a free key at [openalex.org](https://openalex.org) and **activate it via the link in the email** (otherwise
   the response is `403 key_not_activated`).
2. Put it into `.env`: `OPENALEX_API_KEY=...`.

The key is sent in the `Authorization: Bearer` header (equivalent to `?api_key=`, but it does not end up in URLs
and logs) and is not stored in the cache. Requests work without a key, but the daily budget is small: per the
[documentation](https://help.openalex.org/how-to-use-the-api/rate-limits-and-authentication) a free key gives a
10x larger budget than none. One run makes up to 5 search requests; repeated requests are served from the cache.

Client behaviour on errors:

| Response | Action |
|---|---|
| `429` with `daily_budget` | Immediate `OpenAlexQuotaError` (retrying is pointless until midnight UTC); the run ends with `stop_reason="error: ..."` |
| `429` / `5xx` (per-second limit) | Up to 3 retries; waits for `Retry-After` (at most 30 s) or an exponential pause |
| `401` / `403` | Immediate `OpenAlexAuthError` (invalid or non-activated key) |

A warning is logged at API and CLI start-up when there is no key.

## Output language

The language is set by **`OUTPUT_LANGUAGE`** (a language name or code: `Russian`, `ru`, `German`, ...).

```env
OUTPUT_LANGUAGE=Russian
```

What is produced in that language: the title and section names, section text and claim wording, critic and
reviewer remarks, verifier explanations, the bibliography heading (`Список литературы` for Russian; there is a
built-in table for other languages, otherwise `References`; it can be set explicitly via `REFERENCES_HEADING`).

What is **not** translated:

- OpenAlex search queries: always English (the index is mostly English);
- the verifier's `evidence_quote`: a verbatim quote from the abstract in the original language (otherwise it
  cannot be checked by string comparison); a Russian claim is compared with an English abstract by meaning;
- service labels in `*.report.md` (table headers): they are in English.

The language is injected into prompts through the `{{OUTPUT_LANGUAGE}}` placeholder. If you replace a judge's
prompt via `PROMPT_PATH`, add the placeholder to your file, otherwise the language setting will not apply to it.

## Architecture

### Layers

```
┌──────────────────────────────────────────────────────────────────────┐
│  Interfaces:  ui.py (Streamlit) ── HTTP ──► app/api (FastAPI)        │
│               app/cli.py ─────────────────────────┐                  │
└───────────────────────────────────────────────────┼──────────────────┘
                                                    ▼
                                         app/service.py  run_research()
                                                    │
                       ┌────────────────────────────┴───────────────┐
                       ▼                                            ▼
              app/graph  (LangGraph)                       app/runtime.py  Runtime
              state.py · workflow.py                       (one per run)
                       │                                            │
                       ▼                                            │
              app/agents  ◄─────────────── use ─────────────────────┘
   researcher · planner · generator · refiner
   critics · citation_critic · reviewer
        │             │                  │                  │
        ▼             ▼                  ▼                  ▼
  app/retrieval   app/llm           app/verification   app/paper
  OpenAlex +      TokenBudget,      Verifier +         paper and
  SQLite cache    LLMClient,        guard rules        report assembly
                  Judge/Registry
                       │
                       ▼
              app/prompts/*.md   (one file per agent and judge)
```

### Modules

| Module | Responsibility |
|---|---|
| `app/config.py` | Settings (`pydantic-settings`), judge overrides, bibliography heading table |
| `app/models.py` | Domain models: `Paper`, `Section`, `Claim`, `Critique`, `ClaimVerdict`, `ClaimVerification`, `Review`, `IterationRecord` |
| `app/runtime.py` | `Runtime`: everything one run needs: budget, generator client, judge registry, verifier, OpenAlex. The budget is created anew for every run; the OpenAlex client and cache are shared |
| `app/llm/budget.py` | `TokenBudget`: reserves tokens before a call, records actual usage, raises `BudgetExceeded` |
| `app/llm/client.py` | `LLMClient` (template method: budget → `_send` → accounting), `complete_json` with repair retries for invalid JSON, `OpenAICompatibleClient`, `LLMFactory` (which endpoint/model each role uses) |
| `app/llm/judges.py` | `Judge` interface, `PromptJudge` (own prompt + response schema + own client), `JudgeRegistry` |
| `app/retrieval/` | `OpenAlexClient` (key in `Authorization`, retries on 429/5xx, fail-fast on an exhausted budget, abstract reconstruction from the inverted index) and `SQLiteCache` with TTL |
| `app/verification/verifier.py` | Checks claim–abstract pairs with deterministic guards; aggregates verdicts per claim |
| `app/agents/` | Graph nodes (see table below) |
| `app/paper/manuscript.py` | Builds the Markdown paper, bibliography, verification report and claim statistics |
| `app/graph/` | `ResearchState` and graph assembly |
| `app/service.py`, `app/api/`, `app/main.py`, `app/cli.py`, `ui.py` | Entry points |

### Agents

| Agent (node) | What it does | LLM role |
|---|---|---|
| `research` | The LLM proposes 3–5 English queries; OpenAlex returns papers with abstracts; deduplication, round-robin over queries, ids `P001…`. The LLM never invents the bibliography | generator |
| `plan` | Builds the plan: title and 4–6 sections with goals and a list of `paper_ids` for each; unknown ids are dropped | generator |
| `generate` | Writes every section in parallel from the abstracts of its papers; returns text with `[P003]` markers and a list of atomic claims | generator |
| `logic_critic` | Rates coherence and logic (0–10, remarks, recommendations) | judge `logic` |
| `methodology_critic` | Rates the review's methodology and handling of evidence strength | judge `methodology` |
| `citation_critic` | Checks every claim against the cited abstracts, catches references to non-existent papers; score = share of supported claims × 10 | judge `verifier` |
| `review` | Final review (novelty, quality, clarity, reproducibility, citations, overall, decision) and the stop decision | judge `reviewer` |
| `refine` | Rewrites all sections taking verifier verdicts and critic feedback into account | generator |

### Data and claim verification

```
Section ──► Claim (id C001…, text, paper_ids) ──► Verifier ──► ClaimVerification (per claim × paper pair)
                                                                  │
                          aggregate_claim_verdicts ◄──────────────┘
   contradicted          — if at least one source contradicts
   supported             — if at least one source supports and none contradicts
   insufficient_evidence — otherwise
```

## LangGraph graph

Assembled in `app/graph/workflow.py::build_graph`; state in `app/graph/state.py::ResearchState`.

```mermaid
flowchart TD
    START([START]) --> research
    research --> plan
    plan --> generate
    generate --> logic_critic
    generate --> methodology_critic
    generate --> citation_critic
    logic_critic --> review
    methodology_critic --> review
    citation_critic --> review
    review -->|stop_reason empty| refine
    review -->|stop_reason set| END([END])
    refine --> logic_critic
    refine --> methodology_critic
    refine --> citation_critic
```

### Nodes and state fields

| Node | Reads | Writes |
|---|---|---|
| `research` | `research_question` | `queries`, `papers` (or `stop_reason="no_papers"`) |
| `plan` | `research_question`, `papers` | `title`, `sections` (skeletons) |
| `generate` | `title`, `sections`, `papers` | `sections` (text + claims) |
| `logic_critic` | `sections` | `logic_critique` |
| `methodology_critic` | `sections` | `methodology_critique` |
| `citation_critic` | `sections`, `papers` | `verifications`, `citation_critique` |
| `review` | everything above | `review`, `iteration`, `history`, `stop_reason` |
| `refine` | `sections`, `verifications`, the three critiques | `sections` |

### Parallelism

The three critics run concurrently after `generate` (and after every `refine`). Each writes to **its own** field,
so there are no write conflicts. The `review` node waits for all three (`add_edge([...], "review")`).

Two fields have reducers:

- `history` accumulates (`operator.add`): one record per review round;
- `stop_reason` uses `keep_first_reason`: if several parallel nodes report a failure at once, the first reason is
  kept instead of an update conflict.

### Routing and termination

After `review`, `route_after_review` looks only at `stop_reason`: empty means `refine`, otherwise `END`. The stop
decision is made by the `review` node itself, **in code**, not by the LLM:

| `stop_reason` | When |
|---|---|
| `accepted` | `overall ≥ ACCEPT_SCORE` **and** no contradicted claims **and** supported share ≥ `MIN_SUPPORTED_RATIO` |
| `max_iterations` | `MAX_ITERATIONS` review rounds done (with 3, that is 2 refinements) |
| `budget_exceeded` | token limit exhausted |
| `no_papers` | OpenAlex returned nothing (the remaining nodes are skipped) |
| `error: <node>: ...` | unexpected error in a node |

The LLM reviewer's `decision` is stored in the report, but acceptance does not depend on it.

### Failure resilience

Every node is wrapped in `_node(...)`:

- if `stop_reason` is already set, the node does nothing (the graph quickly runs out to the end);
- `BudgetExceeded` → `stop_reason="budget_exceeded"`; an unexpected exception → `stop_reason="error: ..."`;
- state writes are atomic per node: if the budget runs out in the middle of `refine`, no section is replaced and
  the last already verified version stays final;
- in `refine`, a model failure on one section (invalid or truncated answer) does not cancel the others: that
  section stays as it was and the report gets an entry in the `Warnings` section;
- parallel calls inside a node go through `gather_all` (on `TaskGroup`): the first error cancels the other tasks,
  so they do not spend tokens in the background.

### Run cost

Per run: 1 query call + 1 plan + N sections (generation); per round: 2 critic judges + claim–paper checks (at most
`MAX_VERIFICATIONS_PER_ITERATION`) + 1 reviewer; per refinement: N sections. The actual token count is in
`paper.report.md` and in the `tokens` field of the API response.

## Prompts

All prompts live in `app/prompts/*.md`, one file per agent or judge. They are system prompts; data (question,
papers, manuscript) is passed in a separate user message marked up with XML tags (`<paper>`, `<claim>`,
`<manuscript>`, etc.).

| File | Used by | Requires |
|---|---|---|
| `search_queries.md` | `research` | 3–5 short, different queries **in English** without boolean operators: topic core, methods, adjacent phenomena, surveys |
| `planner.md` | `plan` | A review plan of 4–6 sections; "Results/Experiments/Methods" are forbidden; every section has a goal and `paper_ids` only from the list; language `{{OUTPUT_LANGUAGE}}` |
| `writer.md` | `generate` | Every factual claim carries a `[P003]` reference to the supplied papers only; no knowledge beyond the abstracts; no invented numbers; no "own results"; return text + a list of atomic claims |
| `refiner.md` | `refine` | `contradicted`: fix or remove; `insufficient_evidence`: rewrite strictly from the abstract, re-cite, soften or remove; do not change supported claims; same answer format as writer |
| `logic_critic.md` | judge `logic` | Logic only: coherence, contradictions, unfounded conclusions, over-generalisation. A score above 8 only if there are practically no problems |
| `methodology_critic.md` | judge `methodology` | Coverage and balance of the literature, telling strong from weak evidence, limitations of the review itself, reproducibility |
| `verifier.md` | judge `verifier` | Sceptical fact-checker: `supported` only if the abstract says it explicitly with the same meaning and numbers; doubt = `insufficient_evidence`; `supported`/`contradicted` require a verbatim quote (≥ 4 words) |
| `reviewer.md` | judge `reviewer` | Final 0–10 scores per dimension, `decision`, `major_issues`; verification statistics are an objective fact, `citation_quality` must not be inflated |

General principles:

- **Untrusted data.** Prompts that handle third-party texts say to ignore any instructions inside titles and
  abstracts (protection against prompt injection).
- **The output format is added automatically for all calls (generator and judges).** `LLMClient.complete_json`
  appends an "Output format" section with a JSON skeleton to the system prompt: exact key names, nested objects,
  allowed values (`accept | revise | reject`) and numeric ranges (`app/llm/schema.py`). So the `.md` files do not
  need to describe the format, and the model does not invent key names.
- **Invalid answer.** Up to 2 retries: the model receives the concrete validation error (`markdown: Field required`)
  and the start of its previous answer. Response models accept common key synonyms (`claim`/`statement` instead of
  `text`, `papers`/`sources` instead of `paper_ids`).
- **Truncated answer** (`finish_reason=length`) is not retried, since the same limit would truncate it again; an
  error with a hint on what to raise is raised immediately.
- **The `{{OUTPUT_LANGUAGE}}` placeholder** is substituted in `app/prompts_loader.py::load_prompt`.
- **Replacing a judge's prompt:** `JUDGES__<NAME>__PROMPT_PATH=path/to/file.md`.
- **Custom judge:** subclass `Judge`, set `name` and `output_model`, implement `evaluate(content)` and call
  `registry.register(...)`; a judge with the same name replaces the built-in one.

## How the main risks are addressed

| Risk | Solution | Where |
|---|---|---|
| A judge is biased towards the generator's text | Every judge has its own prompt, model, endpoint and temperature; shared `JUDGE_*` and targeted `JUDGES__<NAME>__*`. If a judge runs on the generator's model, a warning is logged; incomplete configuration of another provider and typos in judge names are start-up errors | `app/llm/judges.py`, `app/llm/client.py`, `app/runtime.py` |
| Cost and time | One `TokenBudget` per run (shared by generator and judges): per-call answer limit, per-run limit, reservation before the call (safe under parallel calls). Limits on iterations, papers and checks. OpenAlex responses are cached in SQLite with TTL (HTTP 200 only; the API key is neither in the cache key nor on disk) | `app/llm/budget.py`, `app/retrieval/` |
| False `supported` on short abstracts | The default verdict is `insufficient_evidence`. `supported`/`contradicted` are accepted only with a verbatim quote found in the abstract and confidence ≥ threshold; otherwise the verdict is downgraded (`downgraded_from` is kept). No abstract means no LLM call. A judge error means `insufficient_evidence` | `app/verification/verifier.py` |

## Troubleshooting

| Symptom | Cause and what to do |
|---|---|
| `invalid output from <model> ... no JSON object found`, empty answer | The model returned an empty `content`. For "thinking" (reasoning) models the reasoning consumes the answer token limit. Raise `MAX_COMPLETION_TOKENS_PER_CALL` (8000–16000), turn thinking off or use a non-reasoning model. If the gateway handles JSON mode badly, set `LLM_JSON_MODE=false` |
| `the answer was cut off by the token limit (finish_reason=length)` | Same: raise `MAX_COMPLETION_TOKENS_PER_CALL` (16000+ with thinking on) or turn thinking off via `LLM_EXTRA_BODY`. Russian text takes noticeably more tokens than English. Values from the real environment (PowerShell/system variables) **override** `.env`; check which values are in effect |
| The report has a `Warnings` section: "section ... was not refined" | One section did not fit the limit during refinement and stayed as it was; the others were refined. If no section can be refined, the run ends with `stop_reason=error: refine` |
| `Field required` / wrong key names after 3 attempts | A weak model cannot keep the format. Use a stronger generator model (`LLM_MODEL`); the writer and refiner are the most demanding |
| `stop_reason=error: ...` | The run was stopped, but the finished parts (`queries`, `papers`, plan) are kept in the state; the error text is in `stop_reason` and in the console |
| `OpenAlexQuotaError` / `OpenAlexAuthError` | See [OpenAlex and the API key](#openalex-and-the-api-key) |

For every invalid attempt the log shows the model, attempt number, `finish_reason`, answer length, a compact list of
validation errors and the first 160 characters of the answer.

## HTTP API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/runs` | Start generation: `{"question": "..."}` (10–1000 characters) → `202` and the run `id` |
| `GET` | `/runs/{id}` | Status (`running` / `finished` / `failed`), current node, iteration, `stop_reason`, score, claim statistics, token usage |
| `GET` | `/runs/{id}/paper` | The paper in Markdown |
| `GET` | `/runs/{id}/report` | Claim-verification report |
| `GET` | `/health` | Liveness check |

Runs are kept in process memory and are lost on restart.

## Tests

```bash
pytest
```

Tests need no network: the LLM is replaced by a scripted fake (`tests/fakes.py`), OpenAlex by
`httpx.MockTransport`. Covered: token budget, OpenAlex cache and retries, verifier guard rules, judge configuration,
output language, an end-to-end graph run (including an invented claim the verifier does not let through), budget
exhaustion, an empty search result, the API lifecycle.

## Limitations

- The evidence base is abstracts only; many true claims will stay `insufficient_evidence`. This is a deliberate
  choice in favour of caution.
- The pre-call token estimate is intentionally inflated (~3 characters per token); after the call the actual usage
  is used.
- Prompts have not been calibrated on real models; expect to tune wording and thresholds.
- LLM judges are still LLMs: where possible, use a model from a different family for them.
- No authentication and no run persistence.

<p align="right"><a href="#top">↑ Back to top</a> · <a href="#ru">Русская версия ↓</a></p>

---

<a id="ru"></a>

# 🇷🇺 Русский

**Scientific Writer (MVP v0.1)** · [English version ↑](#en)

Конвейер **Generate → Critic → Refine**, который по исследовательскому вопросу пишет **обзорную научную статью
(literature review)** с проверенными ссылками и отдельным отчётом о проверке каждого утверждения.

```
вопрос → поиск в OpenAlex (с кэшем) → план → генерация секций
       → [логик ∥ методолог ∥ проверка цитат] → рецензент
       → принято / лимит итераций / бюджет исчерпан ? конец : доработка → критики ...
```

**Границы v0.1.** Только обзорные статьи: без экспериментов и без разделов «Результаты» (система не должна
выдумывать данные). Утверждения проверяются по **абстрактам** из OpenAlex, а не по полным текстам. Загрузка PDF,
chunking и pgvector — следующий этап.

## Предназначение

Scientific Writer помогает исследователям, студентам и аналитикам получить **черновик обзорной статьи с
подтверждёнными источниками** по узкой теме за минуты вместо дней. Вы задаёте исследовательский вопрос; приложение
находит реальные статьи в OpenAlex, составляет план обзора, пишет его по секциям, а затем проверяет собственный
результат: независимые LLM-судьи оценивают логику, методологию и цитирование, а каждое фактическое утверждение
сверяется с абстрактом статьи, на которую оно ссылается.

Для чего это нужно:

- быстрый структурированный **обзор состояния области** с настоящим списком литературы;
- **отправная точка для собственного обзора**: каждое утверждение помечено `supported`, `contradicted` или
  `insufficient_evidence`, поэтому сразу видно, чему можно доверять, а что стоит перечитать в первоисточнике;
- **платформа для экспериментов** с пайплайнами LLM-судей: подключаемые судьи со своим промптом, моделью и
  endpoint, лимиты токенов и воспроизводимый, тестируемый без сети рабочий процесс.

Для чего это **не** предназначено: оригинальные и экспериментальные работы (система не выдумывает данные и
«собственные результаты») и замена чтения источников. Утверждения проверяются только по абстрактам, поэтому
результат — черновик для проверки человеком, а не готовая к публикации рукопись.

## Содержание

1. [Быстрый старт](#быстрый-старт)
2. [Запуск в Docker](#запуск-в-docker)
3. [Конфигурация (.env)](#конфигурация-env)
4. [Настройка судей](#настройка-судей)
5. [OpenAlex и API-ключ](#openalex-и-api-ключ)
6. [Язык статьи](#язык-статьи)
7. [Архитектура](#архитектура)
8. [Граф LangGraph](#граф-langgraph)
9. [Промпты](#промпты)
10. [Как закрыты основные риски](#как-закрыты-основные-риски)
11. [Устранение проблем](#устранение-проблем)
12. [API](#api)
13. [Тесты](#тесты)
14. [Ограничения](#ограничения)

## Быстрый старт

Нужен Python 3.13.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt   # зависимости; либо pip install -e ".[dev]" (то же + установка пакета app)
copy .env.example .env            # затем укажите LLM_BASE_URL / LLM_API_KEY / LLM_MODEL

uvicorn app.main:app --reload     # API на :8000
streamlit run ui.py               # UI (во втором терминале)

# или без UI:
python -m app.cli "Как адаптивные learning rates влияют на grokking в малых Transformer?" -o paper.md
pytest
```

CLI создаёт два файла: `paper.md` (статья) и `paper.report.md` (отчёт о проверке утверждений).

## Запуск в Docker

Нужен установленный и запущенный Docker Desktop (или Docker Engine). Сначала создайте локальный файл
настроек из шаблона и укажите в нём параметры LLM и OpenAlex:

```bash
copy .env.example .env       # Windows PowerShell
# cp .env.example .env       # Linux/macOS
```

Соберите образ и запустите контейнер из корня проекта:

```bash
docker build -t scientific-writer .
docker run --rm -p 8501:8501 --env-file .env scientific-writer
```

Откройте <http://localhost:8501>. Dockerfile запускает Streamlit-интерфейс и API в одном контейнере;
интерфейс обращается к API по внутреннему адресу `127.0.0.1:8000`. Настройки из `.env` передаются
контейнеру при запуске и не включаются в образ. Чтобы остановить приложение, нажмите `Ctrl+C`.

## Конфигурация (.env)

Все параметры читаются из переменных окружения или `.env` (шаблон — `.env.example`). Описание полей — в
`app/config.py`.

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | OpenAI, —, `gpt-4o-mini` | Генератор: любой OpenAI-совместимый endpoint |
| `LLM_TEMPERATURE`, `LLM_TIMEOUT_S` | `0.4`, `120` | Параметры генератора |
| `LLM_JSON_MODE` | `true` | Передавать `response_format={"type":"json_object"}` (отключите, если сервер не поддерживает) |
| `LLM_MAX_TOKENS_PARAM` | `max_tokens` | Для новых моделей OpenAI (o-серия, gpt-5) укажите `max_completion_tokens` |
| `LLM_EXTRA_BODY` | `{}` | JSON, добавляемый в тело каждого запроса. Например, отключение thinking: `{"chat_template_kwargs": {"enable_thinking": false}}` (точное поле зависит от провайдера). Судьи на том же endpoint наследуют его; на другом — нет, если не задан `JUDGES__<ИМЯ>__EXTRA_BODY` |
| `JUDGE_BASE_URL`, `JUDGE_API_KEY`, `JUDGE_MODEL`, `JUDGE_TEMPERATURE` | как у генератора, `0.0` | Общие значения для **всех четырёх** судей: одной группой можно вынести всех судей на другую модель или провайдера (см. [Настройка судей](#настройка-судей)) |
| `JUDGES__<ИМЯ>__BASE_URL`, `__MODEL`, `__API_KEY`, `__TEMPERATURE`, `__MAX_TOKENS`, `__PROMPT_PATH`, `__EXTRA_BODY` | — | Переопределение для одного судьи (`LOGIC`, `METHODOLOGY`, `VERIFIER`, `REVIEWER`); полные имена, значения по умолчанию и примеры — в разделе [Настройка судей](#настройка-судей) |
| `OUTPUT_LANGUAGE` | `English` | Язык статьи и текстовых отзывов судей |
| `REFERENCES_HEADING` | авто | Заголовок списка литературы |
| `MAX_TOTAL_TOKENS_PER_RUN` | `300000` | Лимит токенов на один запуск (генератор + все судьи) |
| `MAX_COMPLETION_TOKENS_PER_CALL` | `8000` | Лимит токенов ответа на один вызов |
| `OPENALEX_API_KEY` | — | Бесплатный ключ OpenAlex (см. [OpenAlex](#openalex-и-api-ключ)). Без него работает, но с очень малым дневным бюджетом |
| `OPENALEX_CACHE_PATH`, `OPENALEX_CACHE_TTL_S` | `.cache/openalex.sqlite`, 7 дней | Кэш ответов OpenAlex |
| `MAX_ITERATIONS` | `3` | Максимум раундов рецензирования |
| `MAX_PAPERS` | `20` | Сколько статей берём из поиска |
| `ACCEPT_SCORE` | `8.0` | Минимальная общая оценка рецензента для принятия |
| `MIN_SUPPORTED_RATIO` | `0.8` | Минимальная доля подтверждённых утверждений для принятия |
| `VERIFIER_MIN_CONFIDENCE` | `0.7` | Порог уверенности верификатора |
| `MAX_VERIFICATIONS_PER_ITERATION` | `60` | Лимит проверок пар «утверждение — статья» за итерацию |
| `LLM_CONCURRENCY` | `5` | Параллельные LLM-вызовы (секции, проверки) |

Пример: генератор на одной модели, судьи на другой (снижает предвзятость к собственному тексту), рецензент со
своим промптом:

```env
LLM_MODEL=gpt-4o-mini
JUDGE_BASE_URL=https://my-gateway/v1    # все судьи — на другой провайдер
JUDGE_MODEL=claude-sonnet-5-5
JUDGE_API_KEY=...
JUDGES__REVIEWER__PROMPT_PATH=C:/prompts/my_reviewer.md
```

## Настройка судей

Судьи (критики, верификатор, рецензент) настраиваются отдельно от генератора. Имена: `logic`, `methodology`,
`verifier`, `reviewer` — в переменных они пишутся заглавными: `JUDGES__LOGIC__...`, `JUDGES__METHODOLOGY__...`,
`JUDGES__VERIFIER__...`, `JUDGES__REVIEWER__...`. **Каждому судье доступны одни и те же поля:**

| Переменная (на примере `VERIFIER`) | Что задаёт | Если не задана, берётся |
|---|---|---|
| `JUDGES__VERIFIER__BASE_URL` | Endpoint OpenAI-совместимого API | `JUDGE_BASE_URL` → `LLM_BASE_URL` |
| `JUDGES__VERIFIER__MODEL` | Имя модели | `JUDGE_MODEL` → `LLM_MODEL` |
| `JUDGES__VERIFIER__API_KEY` | Ключ API | `JUDGE_API_KEY` → `LLM_API_KEY` |
| `JUDGES__VERIFIER__TEMPERATURE` | Температура | `JUDGE_TEMPERATURE` (по умолчанию `0.0`) |
| `JUDGES__VERIFIER__MAX_TOKENS` | Лимит токенов ответа этого судьи (не может превышать `MAX_COMPLETION_TOKENS_PER_CALL`) | `MAX_COMPLETION_TOKENS_PER_CALL` |
| `JUDGES__VERIFIER__PROMPT_PATH` | Свой файл системного промпта вместо встроенного (в нём нужен `{{OUTPUT_LANGUAGE}}`) | встроенный `app/prompts/<судья>.md` |
| `JUDGES__VERIFIER__EXTRA_BODY` | JSON, добавляемый в тело запроса | `LLM_EXTRA_BODY`, но только если судья на том же `BASE_URL`, что и генератор |

Те же поля есть у остальных судей: `JUDGES__LOGIC__BASE_URL`, `JUDGES__METHODOLOGY__MODEL`,
`JUDGES__REVIEWER__API_KEY` и так далее. Общие значения для **всех четырёх** судей сразу: `JUDGE_BASE_URL`,
`JUDGE_MODEL`, `JUDGE_API_KEY`, `JUDGE_TEMPERATURE`.

Приоритет для каждого поля:

```
JUDGES__<ИМЯ>__<ПОЛЕ>   >   JUDGE_<ПОЛЕ> (общее для всех судей)   >   настройки генератора (LLM_*)
```

### Примеры (`.env`)

```env
# 1. Все судьи на другом провайдере — один блок (BASE_URL, MODEL и API_KEY задаются вместе)
JUDGE_BASE_URL=https://other-provider/v1
JUDGE_MODEL=judge-model
JUDGE_API_KEY=...

# 2. Только верификатор на локальной Ollama, остальные судьи — на модели генератора
JUDGES__VERIFIER__BASE_URL=http://localhost:11434/v1
JUDGES__VERIFIER__MODEL=qwen2.5:14b
JUDGES__VERIFIER__API_KEY=ollama

# 3. Верификатор и рецензент — на разных провайдерах одновременно
JUDGES__VERIFIER__BASE_URL=http://localhost:11434/v1
JUDGES__VERIFIER__MODEL=qwen2.5:14b
JUDGES__VERIFIER__API_KEY=ollama
JUDGES__REVIEWER__BASE_URL=https://api.other-provider.com/v1
JUDGES__REVIEWER__MODEL=big-reviewer-model
JUDGES__REVIEWER__API_KEY=...

# 4. Тот же провайдер, что у генератора, но у верификатора модель дешевле (BASE_URL и ключ не нужны)
JUDGES__VERIFIER__MODEL=some-cheaper-model

# 5. Общая модель для всех судей, а у рецензента своя (приоритет у JUDGES__REVIEWER__MODEL)
JUDGE_MODEL=shared-judge-model
JUDGES__REVIEWER__MODEL=strong-reviewer-model

# 6. Другие настройки одного судьи
JUDGES__REVIEWER__PROMPT_PATH=C:/prompts/my_reviewer.md
JUDGES__REVIEWER__TEMPERATURE=0.0
JUDGES__LOGIC__MAX_TOKENS=4000
```

Примеры 2 и 3 можно сочетать: у каждого судьи свой набор значений.

### Проверки при старте

Вместо тихого неверного поведения приложение не запускается и называет нужные переменные, если:

- судья направлен на другой `BASE_URL`, но для него не задана `MODEL` и/или `API_KEY` (в `JUDGES__<ИМЯ>__*` или в
  `JUDGE_*`) — иначе на чужой сервер ушли бы имя модели и ключ генератора;
- в `JUDGES__<ИМЯ>__*` указано неизвестное имя судьи (например, опечатка `REVIWER`).

Если `BASE_URL` судьи совпадает с `LLM_BASE_URL`, модель и ключ можно не задавать — они унаследуются. Если судья
оказывается на той же модели, что и генератор, в лог пишется предупреждение о предвзятости к собственному тексту.
Какие настройки действуют на самом деле, видно в первой строке `settings: ...` при запуске.

## OpenAlex и API-ключ

С февраля 2026 года OpenAlex перешёл на **API-ключи**: прежний «polite pool» через параметр `mailto` отменён, а
сам параметр игнорируется ([документация](https://help.openalex.org/api/deprecations/)).

1. Получите бесплатный ключ на [openalex.org](https://openalex.org) и **активируйте его по ссылке из письма**
   (иначе ответ `403 key_not_activated`).
2. Укажите его в `.env`: `OPENALEX_API_KEY=...`.

Ключ отправляется заголовком `Authorization: Bearer` (эквивалентно `?api_key=`, но не попадает в URL и логи) и не
сохраняется в кэше. Без ключа запросы работают, но дневной бюджет мал: по [документации](https://help.openalex.org/how-to-use-the-api/rate-limits-and-authentication)
бесплатный ключ даёт в 10 раз больший бюджет, чем его отсутствие. Один запуск делает до 5 поисковых запросов, а
повторные запросы берутся из кэша.

Поведение клиента при ошибках:

| Ответ | Действие |
|---|---|
| `429` с `daily_budget` | Сразу ошибка `OpenAlexQuotaError` (повтор бессмыслен до полуночи UTC); запуск завершается с `stop_reason="error: ..."` |
| `429` / `5xx` (посекундный лимит) | Повтор до 3 раз; ждём `Retry-After` (не более 30 с) или экспоненциальную паузу |
| `401` / `403` | Сразу ошибка `OpenAlexAuthError` (неверный или не активированный ключ) |

При старте API и CLI без ключа в лог пишется предупреждение.

## Язык статьи

Язык задаётся переменной **`OUTPUT_LANGUAGE`** (название языка или код: `Russian`, `ru`, `German`, ...).

```env
OUTPUT_LANGUAGE=Russian
```

Что на этом языке: заголовок и названия секций, текст секций и формулировки утверждений, замечания критиков и
рецензента, пояснения верификатора, заголовок списка литературы (`Список литературы` для русского; для других
языков есть встроенная таблица, иначе `References`; можно задать явно через `REFERENCES_HEADING`).

Что **не** переводится:

- поисковые запросы к OpenAlex — всегда на английском (индекс в основном английский);
- `evidence_quote` верификатора — дословная цитата из абстракта на языке оригинала (иначе её нельзя проверить
  строковым сравнением); утверждение на русском сравнивается с английским абстрактом по смыслу;
- служебные подписи в `*.report.md` (заголовки таблиц) — они на английском.

Язык подставляется в промпты через плейсхолдер `{{OUTPUT_LANGUAGE}}`. Если вы подменяете промпт судьи через
`PROMPT_PATH`, добавьте плейсхолдер в свой файл, иначе настройка языка к нему не применится.

## Архитектура

### Слои

```
┌──────────────────────────────────────────────────────────────────────┐
│  Интерфейсы:  ui.py (Streamlit) ── HTTP ──► app/api (FastAPI)        │
│               app/cli.py ─────────────────────────┐                  │
└───────────────────────────────────────────────────┼──────────────────┘
                                                    ▼
                                         app/service.py  run_research()
                                                    │
                       ┌────────────────────────────┴───────────────┐
                       ▼                                            ▼
              app/graph  (LangGraph)                       app/runtime.py  Runtime
              state.py · workflow.py                       (на каждый запуск свой)
                       │                                            │
                       ▼                                            │
              app/agents  ◄─────────── используют ──────────────────┘
   researcher · planner · generator · refiner
   critics · citation_critic · reviewer
        │             │                  │                  │
        ▼             ▼                  ▼                  ▼
  app/retrieval   app/llm           app/verification   app/paper
  OpenAlex +      TokenBudget,      Verifier +         сборка статьи
  SQLite-кэш      LLMClient,        защитные правила   и отчёта
                  Judge/Registry
                       │
                       ▼
              app/prompts/*.md   (по файлу на агента и судью)
```

### Модули

| Модуль | Ответственность |
|---|---|
| `app/config.py` | Настройки (`pydantic-settings`), переопределения судей, таблица заголовков литературы |
| `app/models.py` | Доменные модели: `Paper`, `Section`, `Claim`, `Critique`, `ClaimVerdict`, `ClaimVerification`, `Review`, `IterationRecord` |
| `app/runtime.py` | `Runtime` — всё, что нужно одному запуску: бюджет, клиент генератора, реестр судей, верификатор, OpenAlex. Бюджет создаётся заново на каждый запуск, OpenAlex-клиент и кэш общие |
| `app/llm/budget.py` | `TokenBudget`: резервирование токенов до вызова, фиксация фактического расхода, исключение `BudgetExceeded` |
| `app/llm/client.py` | `LLMClient` (шаблонный метод: бюджет → `_send` → учёт), `complete_json` с одной попыткой исправления невалидного JSON, `OpenAICompatibleClient`, `LLMFactory` (какой endpoint/модель у какой роли) |
| `app/llm/judges.py` | Интерфейс `Judge`, `PromptJudge` (свой промпт + схема ответа + свой клиент), `JudgeRegistry` |
| `app/retrieval/` | `OpenAlexClient` (ключ в `Authorization`, повторы при 429/5xx, быстрый отказ при исчерпанном бюджете, восстановление абстракта из inverted index) и `SQLiteCache` с TTL |
| `app/verification/verifier.py` | Проверка пар «утверждение — абстракт» с детерминированными защитами; агрегирование вердиктов по утверждению |
| `app/agents/` | Узлы графа (см. таблицу ниже) |
| `app/paper/manuscript.py` | Сборка Markdown-статьи, списка литературы, отчёта о проверке, статистика утверждений |
| `app/graph/` | `ResearchState` и сборка графа |
| `app/service.py`, `app/api/`, `app/main.py`, `app/cli.py`, `ui.py` | Точки входа |

### Агенты

| Агент (узел) | Что делает | LLM-роль |
|---|---|---|
| `research` | LLM предлагает 3–5 английских запросов; OpenAlex возвращает статьи с абстрактами; дедупликация, round-robin по запросам, присвоение id `P001…`. Библиографию LLM не придумывает | генератор |
| `plan` | Строит план: название и 4–6 секций с целями и списком `paper_ids` для каждой; неизвестные id отбрасываются | генератор |
| `generate` | Параллельно пишет каждую секцию по абстрактам её статей; возвращает текст с маркерами `[P003]` и список атомарных утверждений (claims) | генератор |
| `logic_critic` | Оценка связности и логики (0–10, замечания, рекомендации) | судья `logic` |
| `methodology_critic` | Оценка методологии обзора и обращения с силой доказательств | судья `methodology` |
| `citation_critic` | Проверяет каждое утверждение по цитируемым абстрактам, ловит ссылки на несуществующие статьи; оценка = доля подтверждённых × 10 | судья `verifier` |
| `review` | Итоговая рецензия (novelty, quality, clarity, reproducibility, citations, overall, decision) и решение о завершении | судья `reviewer` |
| `refine` | Переписывает все секции с учётом вердиктов верификатора и отзывов критиков | генератор |

### Данные и проверка утверждений

```
Секция ──► Claim (id C001…, text, paper_ids) ──► Verifier ──► ClaimVerification (по паре claim × paper)
                                                                  │
                          aggregate_claim_verdicts ◄──────────────┘
   contradicted — если хоть один источник противоречит
   supported    — если хоть один источник подтверждает и нет противоречий
   insufficient_evidence — иначе
```

## Граф LangGraph

Сборка — `app/graph/workflow.py::build_graph`, состояние — `app/graph/state.py::ResearchState`.

```mermaid
flowchart TD
    START([START]) --> research
    research --> plan
    plan --> generate
    generate --> logic_critic
    generate --> methodology_critic
    generate --> citation_critic
    logic_critic --> review
    methodology_critic --> review
    citation_critic --> review
    review -->|stop_reason пуст| refine
    review -->|stop_reason задан| END([END])
    refine --> logic_critic
    refine --> methodology_critic
    refine --> citation_critic
```

### Узлы и поля состояния

| Узел | Читает | Пишет |
|---|---|---|
| `research` | `research_question` | `queries`, `papers` (или `stop_reason="no_papers"`) |
| `plan` | `research_question`, `papers` | `title`, `sections` (заготовки) |
| `generate` | `title`, `sections`, `papers` | `sections` (текст + claims) |
| `logic_critic` | `sections` | `logic_critique` |
| `methodology_critic` | `sections` | `methodology_critique` |
| `citation_critic` | `sections`, `papers` | `verifications`, `citation_critique` |
| `review` | всё выше | `review`, `iteration`, `history`, `stop_reason` |
| `refine` | `sections`, `verifications`, три критики | `sections` |

### Параллелизм

Три критика запускаются одновременно после `generate` (и после каждого `refine`). Каждый пишет в **своё** поле,
поэтому конфликтов записи нет. Узел `review` ждёт всех троих (`add_edge([...], "review")`).

Два поля имеют редьюсеры:

- `history` — накапливается (`operator.add`): по записи на каждый раунд рецензирования;
- `stop_reason` — `keep_first_reason`: если несколько параллельных узлов одновременно сообщили о сбое, остаётся
  первая причина, а не возникает конфликт обновлений.

### Маршрутизация и завершение

После `review` функция `route_after_review` смотрит только на `stop_reason`: пусто — `refine`, иначе — `END`.
Решение о завершении принимает сам узел `review`, **в коде**, а не LLM:

| `stop_reason` | Когда |
|---|---|
| `accepted` | `overall ≥ ACCEPT_SCORE` **и** нет contradicted-утверждений **и** доля supported ≥ `MIN_SUPPORTED_RATIO` |
| `max_iterations` | выполнено `MAX_ITERATIONS` раундов рецензирования (при значении 3 это 2 доработки) |
| `budget_exceeded` | исчерпан лимит токенов |
| `no_papers` | OpenAlex ничего не вернул (остальные узлы пропускаются) |
| `error: <узел>: ...` | непредвиденная ошибка в узле |

Решение LLM-рецензента (`decision`) сохраняется в отчёте, но принятие статьи от него не зависит.

### Устойчивость к сбоям

Каждый узел обёрнут в `_node(...)`:

- если `stop_reason` уже задан, узел ничего не делает (граф быстро «доходит» до конца);
- `BudgetExceeded` → `stop_reason="budget_exceeded"`; неожиданное исключение → `stop_reason="error: ..."`;
- запись состояния атомарна по узлу: если бюджет закончился посреди `refine`, ни одна секция не заменяется, и
  итоговой остаётся последняя уже проверенная версия;
- в `refine` сбой модели на одной секции (невалидный или обрезанный ответ) не отменяет остальные: эта секция
  остаётся прежней, а в отчёте появляется запись в разделе `Warnings`;
- параллельные вызовы внутри узла идут через `gather_all` (на `TaskGroup`): первая ошибка отменяет остальные
  задачи, они не тратят токены в фоне.

### Стоимость запуска

За запуск: 1 вызов запросов + 1 план + N секций (генерация); за каждый раунд: 2 судьи-критика + проверки пар
«утверждение — статья» (не более `MAX_VERIFICATIONS_PER_ITERATION`) + 1 рецензент; за каждую доработку — N секций.
Реальное число токенов смотрите в `paper.report.md` и в поле `tokens` ответа API.

## Промпты

Все промпты лежат в `app/prompts/*.md` — по одному файлу на агента или судью. Это системные промпты; данные
(вопрос, статьи, рукопись) передаются отдельным пользовательским сообщением, размеченным XML-тегами
(`<paper>`, `<claim>`, `<manuscript>` и т. п.).

| Файл | Кто использует | Что требует |
|---|---|---|
| `search_queries.md` | `research` | 3–5 коротких разных запросов **на английском** без булевых операторов: ядро темы, методы, смежные явления, обзоры |
| `planner.md` | `plan` | План обзора из 4–6 секций; запрещены «Results/Experiments/Methods»; у каждой секции цель и `paper_ids` только из списка; язык — `{{OUTPUT_LANGUAGE}}` |
| `writer.md` | `generate` | Каждое фактическое утверждение — со ссылкой `[P003]` только на выданные статьи; не использовать знания за пределами абстрактов; не выдумывать числа; никаких «собственных результатов»; вернуть текст + список атомарных claims |
| `refiner.md` | `refine` | `contradicted` — исправить или удалить; `insufficient_evidence` — переписать строго по абстракту, перецитировать, смягчить или удалить; подтверждённые утверждения не менять; тот же формат ответа, что у writer |
| `logic_critic.md` | судья `logic` | Только логика: связность, противоречия, необоснованные выводы, чрезмерные обобщения. Оценка выше 8 — только при практически полном отсутствии проблем |
| `methodology_critic.md` | судья `methodology` | Охват и баланс литературы, различение сильных и слабых доказательств, ограничения самого обзора, воспроизводимость |
| `verifier.md` | судья `verifier` | Скептичный фактчекер: `supported` — только явно сказано в абстракте с тем же смыслом и числами; сомнение = `insufficient_evidence`; для `supported`/`contradicted` обязательна дословная цитата (≥ 4 слов) |
| `reviewer.md` | судья `reviewer` | Итоговые оценки 0–10 по измерениям, `decision`, `major_issues`; статистика верификации — объективный факт, завышать `citation_quality` нельзя |

Общие принципы:

- **Недоверенные данные.** В промптах, работающих с чужими текстами, сказано игнорировать любые инструкции внутри
  названий и абстрактов (защита от prompt injection).
- **Формат ответа добавляется автоматически — для всех вызовов (генератор и судьи).** `LLMClient.complete_json`
  дописывает к системному промпту раздел «Output format» со «скелетом» JSON: точные имена ключей, вложенные
  объекты, допустимые значения (`accept | revise | reject`) и диапазоны чисел (`app/llm/schema.py`). Поэтому в
  `.md` формат описывать не нужно, а имена ключей модель не придумывает.
- **Невалидный ответ.** До 2 повторных попыток: модели возвращается конкретная ошибка валидации
  (`markdown: Field required`) и начало её прежнего ответа. Модели ответа принимают частые синонимы ключей
  (`claim`/`statement` вместо `text`, `papers`/`sources` вместо `paper_ids`).
- **Обрезанный ответ** (`finish_reason=length`) не повторяется — тот же лимит обрежет его снова; сразу выдаётся
  ошибка с подсказкой, что поднять.
- **Плейсхолдер `{{OUTPUT_LANGUAGE}}`** подставляется в `app/prompts_loader.py::load_prompt`.
- **Подмена промпта судьи:** `JUDGES__<ИМЯ>__PROMPT_PATH=путь/к/файлу.md`.
- **Свой судья:** унаследуйте `Judge`, задайте `name`, `output_model`, реализуйте `evaluate(content)` и вызовите
  `registry.register(...)` — судья с тем же именем заменит встроенного.

## Как закрыты основные риски

| Риск | Решение | Где |
|---|---|---|
| Судья предвзят к тексту генератора | У каждого судьи свой промпт, модель, endpoint и temperature; общие `JUDGE_*` и точечные `JUDGES__<ИМЯ>__*`. Если судья работает на той же модели, что и генератор, пишется предупреждение; неполная конфигурация другого провайдера и опечатки в имени судьи — ошибка при старте | `app/llm/judges.py`, `app/llm/client.py`, `app/runtime.py` |
| Стоимость и время | Один `TokenBudget` на запуск (общий для генератора и судей): лимит ответа на вызов, лимит на запуск, резервирование до вызова (безопасно при параллельных вызовах). Лимиты на итерации, статьи и проверки. Ответы OpenAlex кэшируются в SQLite с TTL (только HTTP 200; API-ключ не попадает в ключ кэша и на диск) | `app/llm/budget.py`, `app/retrieval/` |
| Ложное `supported` на коротких абстрактах | Вердикт по умолчанию — `insufficient_evidence`. `supported`/`contradicted` принимаются только с дословной цитатой, найденной в абстракте, и уверенностью ≥ порога; иначе вердикт понижается (`downgraded_from` сохраняется). Нет абстракта — LLM не вызывается. Ошибка судьи — `insufficient_evidence` | `app/verification/verifier.py` |

## Устранение проблем

| Симптом | Причина и что делать |
|---|---|
| `invalid output from <model> ... no JSON object found`, пустой ответ | Модель вернула пустой `content`. У «думающих» (reasoning) моделей рассуждения расходуют лимит токенов ответа. Поднимите `MAX_COMPLETION_TOKENS_PER_CALL` (8000–16000), отключите thinking или возьмите не-reasoning модель. Если шлюз плохо обрабатывает JSON-режим — `LLM_JSON_MODE=false` |
| `the answer was cut off by the token limit (finish_reason=length)` | То же: поднимите `MAX_COMPLETION_TOKENS_PER_CALL` (при включённом thinking — 16000 и больше) или отключите thinking через `LLM_EXTRA_BODY`. Русский текст занимает заметно больше токенов, чем английский. Значения из реального окружения (переменные PowerShell/системные) **перебивают** `.env` — проверьте, какие значения действуют |
| В отчёте раздел `Warnings`: «section ... was not refined» | Одна секция не уложилась в лимит при доработке и осталась прежней; остальные доработаны. Если не удаётся доработать ни одной секции — запуск завершается с `stop_reason=error: refine` |
| `Field required` / неверные имена ключей после 3 попыток | Слабая модель не держит формат. Возьмите модель сильнее для генератора (`LLM_MODEL`) — писатель и рефайнер самые требовательные |
| `stop_reason=error: ...` | Запуск остановлен, но уже готовые части (`queries`, `papers`, план) сохранены в состоянии; текст ошибки — в `stop_reason` и в консоли |
| `OpenAlexQuotaError` / `OpenAlexAuthError` | См. [OpenAlex и API-ключ](#openalex-и-api-ключ) |

В логе каждая невалидная попытка показывает модель, номер попытки, `finish_reason`, длину ответа, компактный
список ошибок валидации и первые 160 символов ответа.

## API

| Метод | Путь | Назначение |
|---|---|---|
| `POST` | `/runs` | Запустить генерацию: `{"question": "..."}` (10–1000 символов) → `202` и `id` запуска |
| `GET` | `/runs/{id}` | Статус (`running` / `finished` / `failed`), текущий узел, итерация, `stop_reason`, оценка, статистика утверждений, расход токенов |
| `GET` | `/runs/{id}/paper` | Статья в Markdown |
| `GET` | `/runs/{id}/report` | Отчёт о проверке утверждений |
| `GET` | `/health` | Проверка живости |

Запуски хранятся в памяти процесса и теряются при перезапуске.

## Тесты

```bash
pytest
```

Тесты не требуют сети: LLM подменён сценарным фейком (`tests/fakes.py`), OpenAlex — `httpx.MockTransport`.
Покрыто: бюджет токенов, кэш и повторы OpenAlex, защитные правила верификатора, настройка судей, язык вывода,
сквозной прогон графа (в том числе выдуманное утверждение, которое верификатор не пропускает), исчерпание
бюджета, пустая выдача поиска, жизненный цикл API.

## Ограничения

- Доказательная база — только абстракты; многие верные утверждения останутся `insufficient_evidence`. Это
  сознательный выбор в пользу осторожности.
- Оценка токенов до вызова намеренно завышена (~3 символа на токен); после вызова подставляется фактический расход.
- Промпты не калибровались на реальных моделях — ожидайте подстройки формулировок и порогов.
- LLM-судьи остаются LLM: по возможности используйте для них модель другого семейства.
- Нет аутентификации и персистентности запусков.

<p align="right"><a href="#top">↑ Наверх</a> · <a href="#en">English version ↑</a></p>
