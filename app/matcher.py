"""Pipeline: extract patient -> GET /studies -> deterministic prefilter -> LLM criteria judge."""
from __future__ import annotations

import asyncio
import os
from typing import Literal

from pydantic import BaseModel, Field

from . import ctgov
from .llm import Usage, structured

MAX_TRIALS_TO_JUDGE = int(os.getenv("MATCHER_MAX_TRIALS", "12"))
JUDGE_CONCURRENCY = int(os.getenv("MATCHER_CONCURRENCY", "6"))


# ---------- 1. Understand the patient ----------

class PatientProfile(BaseModel):
    condition: str | None = Field(description="Primary condition, normalized to its standard medical name, e.g. 'Duchenne Muscular Dystrophy'. null if none stated.")
    age_years: float | None = Field(description="Age in years; null if not stated.")
    sex: Literal["female", "male"] | None = Field(description="null if not stated or not inferable (e.g. 'woman', 'boy' are inferable).")
    location: str | None = Field(description="City / state / country as stated, e.g. 'Boston, Massachusetts'. null if not stated.")
    treatments: list[str] = Field(description="Current or prior treatments, with duration if given.")
    other_facts: list[str] = Field(description="Other clinically relevant facts: disease stage, mobility, comorbidities, pregnancy, etc.")


EXTRACT_SYSTEM = """You turn a plain-language patient description into structured facts for a clinical-trial search.
Only record what the text states or clearly implies ('woman' -> female, '10-year-old boy' -> age 10, male).
Never guess missing facts - leave them null.
The description may span several conversation turns; later turns add to or correct earlier ones."""

# Which facts block a search, and how to ask for them. Decided in code, not by the model:
# models are unreliable at self-reporting what they didn't extract.
KEY_FACT_QUESTIONS = {
    "condition": "What condition or diagnosis are you looking for trials for?",
    "age": "How old is the patient?",
    "sex": "What is the patient's sex (female or male)? Some trials enroll only one.",
}
LOCATION_QUESTION = "Where does the patient live (city and state/country)? This helps find nearby trial sites."


def missing_key_facts(p: PatientProfile) -> list[str]:
    return [k for k, v in (("condition", p.condition), ("age", p.age_years), ("sex", p.sex)) if v is None]


def clarifying_questions(p: PatientProfile) -> list[str]:
    qs = [KEY_FACT_QUESTIONS[k] for k in missing_key_facts(p)]
    return qs + [LOCATION_QUESTION] if qs and not p.location else qs


async def extract_patient(description: str, usage: Usage) -> PatientProfile:
    with usage.time("extract"):
        return await structured(EXTRACT_SYSTEM, description, PatientProfile, usage)


# ---------- 2. Deterministic prefilter (no LLM) ----------

def prefilter(trial: dict, p: PatientProfile) -> str | None:
    """Return a reason to exclude the trial, or None to keep it."""
    if p.age_years is not None:
        if trial["min_age_years"] is not None and p.age_years < trial["min_age_years"]:
            return f"patient age {p.age_years:g} below minimum age {trial['minimum_age']}"
        if trial["max_age_years"] is not None and p.age_years > trial["max_age_years"]:
            return f"patient age {p.age_years:g} above maximum age {trial['maximum_age']}"
    if p.sex and trial["sex"] in ("MALE", "FEMALE") and trial["sex"].lower() != p.sex:
        return f"trial enrolls {trial['sex'].lower()} participants only"
    if trial.get("healthy_volunteers") and not trial["eligibility_criteria"]:
        return "healthy-volunteer study with no criteria"
    return None


# ---------- 3. Judge eligibility criteria (LLM, one call per trial) ----------

class CriterionCheck(BaseModel):
    criterion: str = Field(description="The criterion quoted verbatim (or near-verbatim) from the trial's eligibility text.")
    explanation: str = Field(description="Why the patient meets / fails it, or what information is needed to judge it.")


class TrialJudgement(BaseModel):
    verdict: Literal["likely_eligible", "possibly_eligible", "unlikely_eligible"]
    summary: str = Field(description="One or two sentences on why, for the patient.")
    met_criteria: list[CriterionCheck]
    failed_criteria: list[CriterionCheck]
    unknown_criteria: list[CriterionCheck] = Field(description="Criteria that cannot be judged from the patient description.")


JUDGE_SYSTEM = """You screen one patient against one clinical trial's eligibility criteria.
Rules:
- Quote criteria from the trial text. Never invent criteria.
- Use only facts in the patient profile. If the description doesn't settle a criterion, put it in unknown_criteria - do not assume it is met.
- Exclusion criteria count as met when the patient does NOT have the excluded feature; if you can't tell, it is unknown.
- verdict: unlikely_eligible if any criterion clearly fails (including the trial being for a different condition);
  likely_eligible if the core inclusion criteria (condition, age, sex, key disease features) are met and nothing fails;
  otherwise possibly_eligible.
- Group trivial administrative criteria (consent, ability to attend visits) into at most one unknown item.
- Be concise: at most 6 items per list, most important first."""


async def judge_trial(trial: dict, profile: PatientProfile, description: str, usage: Usage) -> TrialJudgement:
    prompt = (
        f"PATIENT DESCRIPTION:\n{description}\n\n"
        f"EXTRACTED PROFILE:\n{profile.model_dump_json(indent=1)}\n\n"
        f"TRIAL {trial['nct_id']}: {trial['title']}\n"
        f"Type: {trial['study_type']}{' (' + ', '.join(trial['phases']) + ')' if trial['phases'] else ''}\n"
        f"Conditions: {', '.join(trial['conditions'])}\n"
        + (f"Keywords: {', '.join(trial['keywords'])}\n" if trial['keywords'] else "")
        + (f"Interventions: {'; '.join(trial['interventions'])}\n" if trial['interventions'] else "")
        + f"Accepts healthy volunteers: {trial['healthy_volunteers']}\n"
        f"Sex: {trial['sex']}; Age: {trial['minimum_age'] or 'no min'} to {trial['maximum_age'] or 'no max'}\n"
        f"ELIGIBILITY CRITERIA:\n{trial['eligibility_criteria']}"
    )
    return await structured(JUDGE_SYSTEM, prompt, TrialJudgement, usage)


# ---------- Orchestration ----------

VERDICT_RANK = {"likely_eligible": 0, "possibly_eligible": 1, "unlikely_eligible": 2}


async def match(description: str, *, skip_questions: bool = False) -> dict:
    usage = Usage()
    with usage.time("total"):
        result = await _match(description, skip_questions, usage)
    result["meta"] = {**usage.as_dict(), **result.get("meta", {})}  # after the timer closes, so total is set
    return result


async def _match(description: str, skip_questions: bool, usage: Usage) -> dict:
    profile = await extract_patient(description, usage)
    missing = missing_key_facts(profile)
    if "condition" in missing or (missing and not skip_questions):
        return {"status": "needs_info", "profile": profile.model_dump(), "missing": missing,
                "questions": clarifying_questions(profile), "results": []}

    with usage.time("search"):
        trials = await ctgov.search_trials(profile.condition, profile.location)

    kept, excluded = [], []
    for t in trials:
        reason = prefilter(t, profile)
        (excluded if reason else kept).append(t if not reason else {"nct_id": t["nct_id"], "reason": reason})
    # Judge nearby trials first; cap how many we send to the LLM.
    kept.sort(key=lambda t: t.get("near_patient") is not True)
    to_judge = kept[:MAX_TRIALS_TO_JUDGE]

    sem = asyncio.Semaphore(JUDGE_CONCURRENCY)

    async def run(t):
        async with sem:
            try:
                return t, await judge_trial(t, profile, description, usage)
            except Exception as e:  # incl. RefusalError: one bad trial shouldn't sink the request
                return t, e

    with usage.time("judge"):
        judged = await asyncio.gather(*(run(t) for t in to_judge))

    results, errors = [], []
    for t, j in judged:
        if isinstance(j, Exception):
            errors.append({"nct_id": t["nct_id"], "error": str(j)[:200]})
            continue
        if j.verdict == "unlikely_eligible":
            excluded.append({"nct_id": t["nct_id"], "reason": j.summary})
            continue
        if not j.met_criteria:  # a match must cite at least one criterion the patient meets
            excluded.append({"nct_id": t["nct_id"], "reason": "no eligibility criterion confirmed as met"})
            continue
        results.append({
            "nct_id": t["nct_id"],
            "title": t["title"],
            "study_type": t["study_type"],
            "phases": t["phases"],
            "interventions": t["interventions"],
            "url": f"https://clinicaltrials.gov/study/{t['nct_id']}",
            "verdict": j.verdict,
            "why_matched": j.summary,
            "met_criteria": [c.model_dump() for c in j.met_criteria],
            "unknown_criteria": [c.model_dump() for c in j.unknown_criteria],
            "trial_eligibility": {"sex": t["sex"], "minimum_age": t["minimum_age"], "maximum_age": t["maximum_age"],
                                  "min_age_years": t["min_age_years"], "max_age_years": t["max_age_years"]},
            "near_patient": t.get("near_patient"),
            "locations": t["locations"][:5],
        })
    results.sort(key=lambda r: (VERDICT_RANK[r["verdict"]], r["near_patient"] is not True, len(r["unknown_criteria"])))

    meta = {"trials_found": len(trials), "trials_judged": len(to_judge), "judge_errors": errors}
    # Search still ran (skip_questions), but tell the caller what would sharpen the matches.
    return {"status": "ok", "profile": profile.model_dump(), "missing": missing,
            "questions": clarifying_questions(profile) or ([LOCATION_QUESTION] if not profile.location else []),
            "results": results, "excluded": excluded, "meta": meta}
