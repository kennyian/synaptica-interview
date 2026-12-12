"""Run eval cases against /match and report pass/fail.

Usage:
  python evals/run_evals.py                      # in-process (no server needed)
  python evals/run_evals.py --base-url http://localhost:8000
  python evals/run_evals.py -k fabry             # only cases whose name contains 'fabry'
"""
from __future__ import annotations

import argparse
import asyncio
import re
import sys
from pathlib import Path

import httpx
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


# ---------- per-result checks ----------

def _valid_nct_id(r, p):
    return bool(re.fullmatch(r"NCT\d{8}", r["nct_id"] or "")), f"bad id {r['nct_id']}"


def _has_reason(r, p):
    return bool(r["why_matched"]) and len(r["met_criteria"]) > 0, "no reason / met criteria"


def _has_unknown_field(r, p):
    return isinstance(r.get("unknown_criteria"), list), "unknown_criteria missing"


def _age_in_range(r, p):
    age, e = p.get("age_years"), r["trial_eligibility"]
    if age is None:
        return True, ""
    ok = (e["min_age_years"] is None or age >= e["min_age_years"]) and (e["max_age_years"] is None or age <= e["max_age_years"])
    return ok, f"age {age} outside {e['minimum_age']}-{e['maximum_age']}"


def _sex_compatible(r, p):
    sex, ts = p.get("sex"), r["trial_eligibility"]["sex"]
    return (not sex or ts in ("ALL", None) or ts.lower() == sex), f"trial sex {ts} vs patient {sex}"


RESULT_CHECKS = {f.__name__.lstrip("_"): f for f in (_valid_nct_id, _has_reason, _has_unknown_field, _age_in_range, _sex_compatible)}


def evaluate(case: dict, resp: dict) -> list[str]:
    """Return a list of failure messages (empty = pass)."""
    exp, fails = case["expect"], []
    results, profile = resp.get("results", []), resp.get("profile", {})

    if "status" in exp and resp.get("status") != exp["status"]:
        fails.append(f"status {resp.get('status')!r} != {exp['status']!r}")

    pe = exp.get("profile", {})
    if "age_years" in pe and profile.get("age_years") != pe["age_years"]:
        fails.append(f"age {profile.get('age_years')} != {pe['age_years']}")
    if "sex" in pe and profile.get("sex") != pe["sex"]:
        fails.append(f"sex {profile.get('sex')} != {pe['sex']}")
    for key, field in (("condition_contains", "condition"), ("location_contains", "location")):
        if key in pe and pe[key].lower() not in (profile.get(field) or "").lower():
            fails.append(f"{field} {profile.get(field)!r} lacks {pe[key]!r}")

    if "min_results" in exp and len(results) < exp["min_results"]:
        fails.append(f"{len(results)} results < {exp['min_results']}")
    if "max_results" in exp and len(results) > exp["max_results"]:
        fails.append(f"{len(results)} results > {exp['max_results']}")

    for check in exp.get("all_results", []):
        for r in results:
            ok, msg = RESULT_CHECKS[check](r, profile)
            if not ok:
                fails.append(f"{check} failed on {r['nct_id']}: {msg}")

    if "questions_mention" in exp:
        qs = " ".join(resp.get("questions", [])).lower()
        if not any(s.lower() in qs for s in exp["questions_mention"]):
            fails.append(f"questions {resp.get('questions')} mention none of {exp['questions_mention']}")
    return fails


async def run_case(client: httpx.AsyncClient, case: dict) -> tuple[dict, list[str]]:
    sid, resp = None, {}
    for turn in case["turns"]:
        r = await client.post("/match", json={"description": turn, "session_id": sid}, timeout=600)
        r.raise_for_status()
        resp = r.json()
        sid = resp["session_id"]
    return resp, evaluate(case, resp)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url")
    ap.add_argument("-k", default="", help="substring filter on case name")
    ap.add_argument("--cases", default=str(ROOT / "evals" / "cases.yaml"))
    args = ap.parse_args()

    cases = [c for c in yaml.safe_load(open(args.cases, encoding="utf-8")) if args.k in c["name"]]
    if args.base_url:
        client = httpx.AsyncClient(base_url=args.base_url)
    else:
        from app.main import app
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    passed, total_cost = 0, 0.0
    async with client:
        for case in cases:
            try:
                resp, fails = await run_case(client, case)
            except Exception as e:
                resp, fails = {}, [f"error: {type(e).__name__}: {e}"]
            meta = resp.get("meta", {})
            cost = meta.get("cost_usd")
            total_cost += cost or 0
            mark = "PASS" if not fails else "FAIL"
            passed += not fails
            print(f"[{mark}] {case['name']:<42} results={len(resp.get('results', [])):<3} "
                  f"tokens={meta.get('input_tokens', 0)}/{meta.get('output_tokens', 0):<6} "
                  f"cost={'$%.4f' % cost if cost is not None else 'n/a'} "
                  f"time={meta.get('timings_ms', {}).get('total', 0) / 1000:.1f}s")
            for f in fails[:5]:
                print(f"        - {f}")

    print(f"\n{passed}/{len(cases)} passed   total cost " + (f"${total_cost:.4f}" if total_cost else "n/a (model price unknown)"))
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
