"""Thin client for the ClinicalTrials.gov v2 API: GET /studies."""
from __future__ import annotations

import re
from typing import Any

import httpx

BASE_URL = "https://clinicaltrials.gov/api/v2/studies"
OPEN_STATUSES = "RECRUITING,NOT_YET_RECRUITING"
# Only the fields matching needs (see FIELD_NOTES). A full study record is ~14 KB+, mostly
# results, sponsor, oversight, outcomes and dates, none of which affect eligibility.
FIELDS = ",".join([
    # identity / display
    "NCTId", "BriefTitle", "OverallStatus",
    # what the trial is about: condition match + context for the judge
    "Condition", "Keyword", "StudyType", "Phase", "InterventionType", "InterventionName",
    # eligibility: structured fields for the code prefilter, free text for the LLM judge
    "EligibilityCriteria", "HealthyVolunteers", "Sex", "MinimumAge", "MaximumAge",
    # where: per-site recruiting status so we only show open sites
    "LocationFacility", "LocationCity", "LocationState", "LocationCountry", "LocationStatus",
])
FIELD_NOTES = """
Skipped on purpose: officialTitle, briefSummary/detailedDescription (eligibility text is the source of truth),
sponsor/oversight/IPD modules, all dates, enrollment & masking design info, armGroups (interventions suffice),
outcomes, stdAges (redundant with min/max age), studyPopulation/samplingMethod, zip/geoPoint/contacts,
derivedSection (MeSH; query.cond already expands synonyms) and the whole resultsSection.
"""
HEADERS = {"User-Agent": "clinical-trial-matcher/0.1", "Accept": "application/json"}


async def get_studies(client: httpx.AsyncClient, *, condition: str, location: str | None = None,
                      page_size: int = 50) -> list[dict[str, Any]]:
    """GET /studies for open trials matching a condition (and optionally a location)."""
    params = {
        "query.cond": condition,
        "filter.overallStatus": OPEN_STATUSES,
        "fields": FIELDS,
        "pageSize": page_size,
        "format": "json",
    }
    if location:
        params["query.locn"] = location
    resp = await client.get(BASE_URL, params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return [_flatten(s) for s in resp.json().get("studies", [])]


async def search_trials(condition: str, location: str | None, *, min_results: int = 10,
                        page_size: int = 50) -> list[dict[str, Any]]:
    """Search near the patient first; if that's thin, widen to all locations.

    Rare diseases (e.g. Fabry in Boston) often have only 1-2 local trials, so a
    strict location filter would hide trials the patient could travel to.
    """
    async with httpx.AsyncClient() as client:
        trials: dict[str, dict] = {}
        if location:
            for t in await get_studies(client, condition=condition, location=location, page_size=page_size):
                t["near_patient"] = True
                trials[t["nct_id"]] = t
        if len(trials) < min_results:
            for t in await get_studies(client, condition=condition, page_size=page_size):
                if t["nct_id"] not in trials:
                    t["near_patient"] = False if location else None
                    trials[t["nct_id"]] = t
        return list(trials.values())


class TrialNotFound(Exception):
    pass


async def get_study(nct_id: str) -> dict[str, Any]:
    """GET /studies/{nctId}: the full record (all sections), for answering questions about one trial."""
    async with httpx.AsyncClient() as client:
        resp = await client.get(f"{BASE_URL}/{nct_id}", params={"format": "json"}, headers=HEADERS, timeout=30)
    if resp.status_code == 404:
        raise TrialNotFound(f"{nct_id} not found on ClinicalTrials.gov")
    resp.raise_for_status()
    return resp.json()


OPEN_SITE_STATUSES = {"RECRUITING", "NOT_YET_RECRUITING", None}  # None = site status not reported


def _flatten(study: dict) -> dict[str, Any]:
    """Map the nested study JSON to the flat record the matcher uses (requested fields only)."""
    ps = study.get("protocolSection", {})
    elig = ps.get("eligibilityModule", {})
    design = ps.get("designModule", {})
    conds = ps.get("conditionsModule", {})
    locs = [l for l in ps.get("contactsLocationsModule", {}).get("locations", [])
            if l.get("status") in OPEN_SITE_STATUSES]
    return {
        "nct_id": ps.get("identificationModule", {}).get("nctId"),
        "title": ps.get("identificationModule", {}).get("briefTitle"),
        "status": ps.get("statusModule", {}).get("overallStatus"),
        "study_type": design.get("studyType"),
        "phases": [p for p in design.get("phases", []) if p != "NA"],
        "conditions": conds.get("conditions", []),
        "keywords": conds.get("keywords", []),
        "interventions": [f"{i.get('type', '').title()}: {i.get('name')}"
                          for i in ps.get("armsInterventionsModule", {}).get("interventions", [])],
        "eligibility_criteria": elig.get("eligibilityCriteria", ""),
        "healthy_volunteers": elig.get("healthyVolunteers"),
        "sex": elig.get("sex", "ALL"),
        "minimum_age": elig.get("minimumAge"),
        "maximum_age": elig.get("maximumAge"),
        "min_age_years": parse_age_years(elig.get("minimumAge")),
        "max_age_years": parse_age_years(elig.get("maximumAge")),
        "locations": [
            ", ".join(x for x in (l.get("facility"), l.get("city"), l.get("state"), l.get("country")) if x)
            for l in locs
        ],
    }


_UNIT_YEARS = {"year": 1, "month": 1 / 12, "week": 1 / 52, "day": 1 / 365, "hour": 1 / 8760, "minute": 1 / 525600}


def parse_age_years(value: str | None) -> float | None:
    """'18 Years' -> 18.0, '6 Months' -> 0.5, 'N/A' / None -> None."""
    if not value:
        return None
    m = re.match(r"\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]+)", value)
    if not m:
        return None
    unit = m.group(2).lower().rstrip("s")
    return float(m.group(1)) * _UNIT_YEARS.get(unit, 1)
