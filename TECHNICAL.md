# Technical overview

A FastAPI service in Python. It uses **Gemini** (`google-genai`) for language understanding, the free
**ClinicalTrials.gov API v2** for trial data, and **Playwright** (headless Chromium) for the sign-up agent.

## Layout

| File | What it does |
|---|---|
| `app/main.py` | HTTP endpoints, in-memory sessions, serves the web page |
| `app/matcher.py` | The `/match` pipeline: extract, search, filter, judge, rank |
| `app/ctgov.py` | ClinicalTrials.gov client: search trials, fetch one full record |
| `app/trial_chat.py` | Q&A about one trial, grounded in its record |
| `app/apply_agent.py` | Browser agent that fills a trial's interest form |
| `app/llm.py` | Gemini client, JSON-schema outputs, retries, cost and timing |
| `app/static/index.html` | The single-page web UI (plain HTML and JS) |
| `evals/` | Test cases and the runner |

## Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /match` | `{description, session_id?, skip_questions?}` → trials or clarifying questions |
| `POST /trials/{nct_id}/chat` | `{question, chat_id?, match_session_id?}` → answer about one trial |
| `POST /apply` | `{trial_id, patient: {name, email, phone}}` → status, screenshot, step log |
| `GET /` | Web UI. `/docs` has the auto-generated API docs. |

## How matching works (`/match`)

1. **Extract.** One LLM call turns the text into a typed profile: condition, age, sex, location, treatments,
   other facts. For a conversation, all turns are re-read together, so later answers fill gaps or correct earlier ones.
2. **Ask if needed.** *Code*, not the model, checks whether condition, age or sex is missing, and returns
   `needs_info` with questions. Models proved unreliable at reporting what they didn't extract.
3. **Search.** `GET /api/v2/studies` for recruiting trials with that condition, near the patient first, widening
   to all locations if fewer than 10 are found (rare diseases often have only one or two local trials).
   Only the fields needed for matching are requested.
4. **Prefilter.** Plain code drops trials that fail on age or sex. This costs nothing and needs no LLM.
5. **Judge.** One LLM call per remaining trial, up to 12 in parallel. Each returns a verdict plus the criteria
   met, failed and unknown, quoted from the trial's own eligibility text.
6. **Rank.** "Unlikely" trials, and trials with no criterion confirmed as met, are moved to `excluded` with a
   reason. The rest are ordered by likely before possibly, nearby first, then fewest unknowns.

## How trial Q&A works (`/trials/{id}/chat`)

- Fetches the **full** record (`GET /studies/{id}`, cached 1 h) and turns it into named sections: summary, design,
  arms, outcomes, eligibility, dates, contacts, locations.
- The model must answer only from those sections and name the ones it used. Names that don't match a real
  section are dropped. If the record doesn't say, it returns `answered_from_record: false` and points to the study contact.
- With `match_session_id`, the patient's conversation is included, so "could the patient qualify?" works.
  `chat_id` keeps follow-up context for each trial.

## How the sign-up agent works (`/apply`)

A loop of at most 15 steps and 120 s. Each step, **code** lists the visible page elements, **the model** picks one
action (`click`, `fill` or `finish`), and **code** runs it. Each step is a single stateless call.

Submitting is prevented **in code**, not just by the prompt:
- Every non-GET network request is blocked, and service workers are disabled.
- Form `submit` events and `form.submit()` / `requestSubmit()` are cancelled.
- Clicks on submit buttons, captchas and off-site links are refused, and there is no key-press action.
- The model only chooses *which* field gets the name, email or phone. Code types the values, so personal details never reach the LLM.
- Success ("form filled, waiting for the patient") is declared by code once the fields are verified and the human check is visible.

## Cost and latency

Every response has a `meta` block with `response_time_ms`, per-stage `timings_ms`, LLM calls, tokens and `cost_usd`.
Cost is computed per call from the model that **actually served** it (`response.model_version`), at Gemini's
paid-tier list prices. For example, `gemini-3.5-flash` is served by `gemini-3.6-flash`. Free-tier keys aren't
billed, so on those it shows what the request would cost on a paid key. Calls that hit a rate limit (429) or
overload (5xx) are retried with backoff.

Typical cost with flash-lite: a full search is under $0.01, and a question about a trial is about $0.001.

## Evals

`python evals/run_evals.py` (or `-k <name>` for one case) runs 7 cases from `evals/cases.yaml` in-process. They check
properties that stay true as trial data changes, rather than fixed trial IDs:
- correct extraction
- valid NCT IDs
- every result within the trial's age and sex limits
- every result cites a met criterion
- questions asked when facts are missing
- facts filled across a two-turn conversation

## Configuration (`.env` or environment)

| Variable | Default | |
|---|---|---|
| `GEMINI_API_KEY` | (required) | Google AI Studio key |
| `MATCHER_MODEL` | `gemini-3.5-flash` | Any Gemini model |
| `MATCHER_THINKING` | `low` | Gemini thinking level |
| `MATCHER_MAX_TRIALS` / `MATCHER_CONCURRENCY` | `12` / `6` | Trials judged per search / judged in parallel |
| `LLM_RETRY_ATTEMPTS` | `6` | Retries on 429 / 5xx |
| `LLM_PRICE_INPUT` / `LLM_PRICE_OUTPUT` | unset | USD per 1M tokens, overrides the price table |

## Known limits

- Sessions and chats live in memory: lost on restart and not shared across server processes.
- The free Gemini tier (about 5 requests per minute) makes a full search slow. A paid key, or a lower `MATCHER_MAX_TRIALS`, fixes this.
- The sign-up agent is limited to `clinicaltrials.ucsf.edu`.
- Results are a screening aid, not medical advice.
