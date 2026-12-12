"""/apply agent: open a trial's sign-up page in a server-side browser, let Claude find and fill
the interest form, and stop at the human check. It never submits.

Safety is enforced in code, not just in the prompt:
  1. Network guard - every non-GET request is aborted, so a form POST cannot leave the browser.
  2. DOM guard - an init script cancels every form `submit` event and stubs form.submit()/requestSubmit().
  3. Tool guard - the agent can only click elements we enumerate; submit buttons, captcha widgets and
     links off the trial site are refused. There is no "press key" tool (Enter could submit).
  4. The agent never sees or types patient details: `fill` takes a field name ("name"/"email"/"phone")
     and the code inserts the value. No PII goes to the LLM and the model can't mistype or invent it.
  5. Hard caps on agent steps and wall-clock time; the loop stops in code once the human check is
     visible and all three fields are verified filled.
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

from typing import Literal

from playwright.sync_api import Page, Request, Route, sync_playwright
from pydantic import BaseModel, Field, ValidationError

from . import llm
from .llm import Usage

MAX_STEPS = 15          # agent decisions (LLM calls)
MAX_SECONDS = 120
TRIAL_URL = "https://clinicaltrials.ucsf.edu/trial/{nct_id}"
ALLOWED_HOST = "clinicaltrials.ucsf.edu"
SUCCESS = "form filled, waiting for the patient"

SUBMIT_WORDS = re.compile(r"\b(submit|send|sign me up|apply now|confirm|register)\b", re.I)
HUMAN_CHECK_SELECTOR = ".g-recaptcha, iframe[src*='recaptcha'], iframe[src*='hcaptcha'], iframe[src*='turnstile']"

# --- guard 2: runs in every frame before page scripts ---
NO_SUBMIT_JS = """
(() => {
  window.__blockedSubmits = 0;
  document.addEventListener('submit', e => { e.preventDefault(); e.stopImmediatePropagation(); window.__blockedSubmits++; }, true);
  HTMLFormElement.prototype.submit = function () { window.__blockedSubmits++; };
  HTMLFormElement.prototype.requestSubmit = function () { window.__blockedSubmits++; };
})();
"""

# Tag visible interactive elements with ids and describe them (never return input values).
LIST_ELEMENTS_JS = """
() => {
  const vis = el => { const r = el.getBoundingClientRect(), s = getComputedStyle(el);
    return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none'; };
  const labelOf = el => {
    if (el.id) { const l = document.querySelector(`label[for="${el.id}"]`); if (l) return l.innerText; }
    return el.getAttribute('aria-label') || el.placeholder || el.innerText || el.value || el.name || '';
  };
  const out = []; let n = 0;
  // When a dialog is open, only list what's inside it - the page behind is noise for the agent.
  const dialog = [...document.querySelectorAll('[role=dialog], .modal.show, dialog[open]')].find(vis);
  const root = dialog || document;
  document.querySelectorAll('[data-agent-id]').forEach(el => el.removeAttribute('data-agent-id'));
  root.querySelectorAll('a, button, input, textarea, select, [role=button]').forEach(el => {
    if (!vis(el) || el.type === 'hidden') return;
    const id = String(++n); el.setAttribute('data-agent-id', id);
    const tag = el.tagName.toLowerCase();
    const isField = (tag === 'input' && !['submit','button','image','checkbox','radio'].includes(el.type)) || tag === 'textarea';
    out.push({ id, tag, type: el.type || '', name: el.name || '',
      text: labelOf(el).replace(/\\s+/g, ' ').trim().slice(0, 80),
      in_form: !!el.closest('form'), filled: isField ? el.value.length > 0 : undefined });
  });
  return out;
}
"""


@dataclass
class Patient:
    name: str
    email: str
    phone: str


@dataclass
class ApplyRun:
    steps: list[str] = field(default_factory=list)
    blocked_requests: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)

    def log(self, msg: str) -> None:
        self.steps.append(msg)


class AgentAction(BaseModel):
    """The single next browser action. One structured call per step: no multi-turn tool state, so it
    keeps every step independent. Action fields come first so they're emitted before
    any free text (some models ramble or degenerate inside long strings)."""
    action: Literal["click", "fill", "finish"]
    element_id: str | None = Field(description="Just the number after id= in the listing, e.g. \"3\" (for click / fill); null for finish.")
    patient_field: Literal["name", "email", "phone"] | None = Field(
        description="For fill: which patient detail goes in this field. The system types the value; null otherwise.")
    thought: str = Field("", description="Why, in at most 12 words.")


ACTION_FORMAT = """
Reply with ONLY one compact JSON object and nothing else, e.g.
{"action": "click", "element_id": "23", "patient_field": null, "thought": "opens the interest form"}
{"action": "fill", "element_id": "2", "patient_field": "email", "thought": "email field"}"""


def _parse_action(text: str) -> AgentAction | None:
    """Lenient parse: first complete JSON object (ignoring trailing junk), else regex out the action fields.
    The result is still validated by the Pydantic model, so nothing unvalidated reaches the browser."""
    start = text.find("{")
    if start >= 0:
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[start:])
            return AgentAction.model_validate(obj)
        except (ValueError, ValidationError):
            pass
    fields = {k: (m.group(1) if (m := re.search(rf'"{k}"\s*:\s*"([^"]*)"', text)) else None)
              for k in ("action", "element_id", "patient_field")}
    try:
        return AgentAction.model_validate({**fields, "thought": "(recovered from malformed JSON)"})
    except ValidationError:
        return None


SYSTEM = """You operate a web browser to start a clinical-trial interest form for a patient.
Goal: open the "I'm interested" form on the trial page, fill the patient's name, email and phone, then finish
as soon as the "Are you human?" check is visible. Never submit the form or touch the human check - the patient does that.
Each turn you get a fresh listing of the page's visible elements and the steps taken so far. Return exactly one next action.
Elements marked filled=True are already done - don't fill them again."""


def _guard_route(run: ApplyRun):
    def handler(route: Route, request: Request):
        host = urlparse(request.url).hostname or ""
        if request.method != "GET":
            run.blocked_requests.append(f"{request.method} {request.url[:100]}")
            return route.abort()
        if request.is_navigation_request() and request.frame.parent_frame is None and host != ALLOWED_HOST:
            run.blocked_requests.append(f"navigation to {host}")
            return route.abort()
        return route.continue_()
    return handler


def _human_check_visible(page: Page) -> bool:
    return any(el.is_visible() for el in page.query_selector_all(HUMAN_CHECK_SELECTOR))


def _click_refusal(page: Page, element_id: str) -> str | None:
    """Return why a click is not allowed, or None if it is."""
    info = page.evaluate("""id => { const el = document.querySelector(`[data-agent-id="${id}"]`); if (!el) return null;
        const form = el.closest('form');
        return { tag: el.tagName.toLowerCase(), type: (el.getAttribute('type') || '').toLowerCase(),
                 text: (el.innerText || el.value || el.getAttribute('aria-label') || '').trim(),
                 in_form: !!form, href: el.href || '',
                 in_captcha: !!el.closest('.g-recaptcha, .h-captcha, .cf-turnstile') }; }""", element_id)
    if info is None:
        return "unknown element id - call read_page again"
    if info["in_captcha"]:
        return "blocked: the human check is for the patient"
    is_submit = (info["tag"] == "button" and info["type"] in ("", "submit") and info["in_form"]) or \
                (info["tag"] == "input" and info["type"] in ("submit", "image"))
    if is_submit or SUBMIT_WORDS.search(info["text"]):
        return f"blocked: '{info['text'][:40]}' would submit the form"
    if info["href"] and (urlparse(info["href"]).hostname or ALLOWED_HOST) != ALLOWED_HOST:
        return "blocked: link leaves the trial site"
    return None


def _verify_filled(page: Page, patient: Patient) -> dict[str, bool]:
    values = page.evaluate("() => [...document.querySelectorAll('input, textarea')].filter(e => e.offsetParent).map(e => e.value)")
    return {"name": patient.name in values, "email": patient.email in values, "phone": patient.phone in values}


def _screenshot(page: Page) -> bytes:
    """Screenshot just the form when we can find it (nicer on a phone), else the viewport."""
    page.evaluate("() => document.activeElement && document.activeElement.blur()")  # no focus ring in the image
    form = page.query_selector("form:has(input[type=email])")
    target = form.evaluate_handle("f => f.closest('.modal-content') || f").as_element() if form else None
    if target and target.is_visible():
        try:
            return target.screenshot(timeout=10_000)
        except Exception:  # noqa: BLE001 - fall back to the viewport rather than lose the image
            pass
    return page.screenshot(timeout=10_000)


def run_apply(nct_id: str, patient: Patient) -> dict:
    run = ApplyRun()
    t0 = time.perf_counter()
    status, reason, shot = "failed", "", None

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            # Phone-sized viewport so the screenshot reads well in the app.
            ctx = browser.new_context(viewport={"width": 430, "height": 932}, device_scale_factor=2, is_mobile=True,
                                      has_touch=True, service_workers="block")  # SW requests would bypass ctx.route
            ctx.add_init_script(NO_SUBMIT_JS)
            ctx.route("**/*", _guard_route(run))
            page = ctx.new_page()
            url = TRIAL_URL.format(nct_id=nct_id)
            page.goto(url, wait_until="domcontentloaded", timeout=45_000)
            run.log(f"Opened {url}")

            status, reason = _agent_loop(page, patient, run, t0)
            filled = _verify_filled(page, patient)
            if status != "failed" and not all(filled.values()):
                status, reason = "failed", f"fields not filled: {[k for k, v in filled.items() if not v]}"
            if status != "failed" and not _human_check_visible(page):
                status, reason = "failed", "human check not visible"
            blocked_submits = page.evaluate("() => window.__blockedSubmits || 0")
            try:
                shot = _screenshot(page)
                run.log("Took screenshot of the form" + ("" if status == "failed" else " - stopped before the human check, nothing submitted"))
            except Exception as e:  # noqa: BLE001 - a missing image must not hide the real outcome
                run.log(f"Screenshot failed: {type(e).__name__}")
        except Exception as e:  # noqa: BLE001 - report any browser/LLM failure to the app
            status, reason, blocked_submits = "failed", f"{type(e).__name__}: {e}"[:300], None
        finally:
            browser.close()

    run.usage.timings_ms["total"] = (time.perf_counter() - t0) * 1000
    return {
        "status": status if status == "failed" else SUCCESS,
        "reason": reason,
        "trial_id": nct_id,
        "screenshot_png_base64": base64.b64encode(shot).decode() if shot else None,
        "steps": run.steps,
        "safety": {"submitted": False, "blocked_requests": run.blocked_requests, "blocked_submit_events": blocked_submits},
        "meta": run.usage.as_dict(),
    }


def _agent_loop(page: Page, patient: Patient, run: ApplyRun, t0: float) -> tuple[str, str]:
    """observe (code) -> decide (one structured LLM call) -> act (code, guarded). Repeat up to MAX_STEPS."""
    feedback = ""  # result of the previous action, shown to the model next step
    for step in range(1, MAX_STEPS + 1):
        if time.perf_counter() - t0 > MAX_SECONDS:
            return "failed", f"time limit {MAX_SECONDS}s reached"

        listing, _ = _execute(page, "read_page", {}, patient, run)
        # Stop in code as soon as the goal state is reached - don't rely on the model to stop.
        if all(_verify_filled(page, patient).values()) and _human_check_visible(page):
            run.log("Reached the 'Are you human?' check with all fields filled - stopping")
            return "ok", "reached human check"

        filled = _verify_filled(page, patient)
        progress = (f"Progress: form open={_form_visible(page)}; filled: "
                    + ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in filled.items())
                    + f"; human check visible={_human_check_visible(page)}")
        prompt = (f"Page: {page.url}\n{progress}\n\nVisible elements:\n{listing}\n\nSteps so far:\n"
                  + "\n".join(f"- {s}" for s in run.steps)
                  + (f"\n\nResult of your last action: {feedback}" if feedback else "")
                  + "\n\nWhat is the single next action?")
        resp = llm.client().models.generate_content(
            # JSON schema enforced by Gemini; the output cap (incl. thinking) makes a runaway reply fail fast.
            model=llm.MODEL, contents=prompt,
            config=llm.config(SYSTEM + ACTION_FORMAT, AgentAction, max_tokens=2000, thinking="low"),
        )
        run.usage.add(resp)
        # Parsed leniently and validated by Pydantic, so nothing unvalidated reaches the browser.
        act = _parse_action(resp.text or "")
        if act is None:
            feedback = "Your last reply was not a valid action. Reply with one compact JSON action."
            run.log(f"Step {step}: invalid reply from the model - retrying")
            continue

        if act.action == "finish" and _form_visible(page) and not all(filled.values()):
            feedback = "Not done: the form is open but some fields are empty - fill them before finishing."
            run.log(f"Step {step}: agent tried to finish early - told to keep going")
            continue
        if act.action == "finish":
            run.log(f"Step {step}: agent finished - {act.thought}")
            return "failed", f"agent stopped early: {act.thought}"  # success is only ever declared by code above
        if not act.element_id or (act.action == "fill" and not act.patient_field):
            feedback = f"{act.action} needs element_id" + (" and patient_field" if act.action == "fill" else "")
            run.log(f"Step {step}: incomplete {act.action} action - retrying")
            continue
        feedback, is_error = _execute(page, act.action, act.model_dump(), patient, run)
        if is_error:  # successes are logged by _execute itself
            run.log(f"Step {step}: {act.action} [{act.element_id}] failed - {feedback}")

    return "failed", f"step limit {MAX_STEPS} reached"


def _form_visible(page: Page) -> bool:
    form = page.query_selector("form:has(input[type=email])")
    return bool(form and form.is_visible())


def _execute(page: Page, name: str, args: dict, patient: Patient, run: ApplyRun) -> tuple[str, bool]:
    try:
        if name == "read_page":
            elements = page.evaluate(LIST_ELEMENTS_JS)
            human = _human_check_visible(page)
            lines = [f"id={e['id']}: {e['tag']}{'/' + e['type'] if e['type'] else ''} '{e['text']}'"
                     + (" in-form" if e["in_form"] else "") + ("" if e["filled"] is None else f" filled={e['filled']}")
                     for e in elements]
            return f"human_check_visible={human}\n" + "\n".join(lines[:120]), False

        # Accept only the number: models write "3", "[3]", "id=3"... and the value goes into a CSS
        # selector, so never pass free text through.
        m = re.search(r"\d+", str(args.get("element_id") or ""))
        if not m:
            return "element_id must be the number from the listing, e.g. \"3\"", True
        args = {**args, "element_id": m.group()}
        el = page.query_selector(f"[data-agent-id='{args['element_id']}']")
        if el is None:
            return "unknown element id - pick one from the current listing", True

        if name == "click":
            refusal = _click_refusal(page, args["element_id"])
            label = (el.inner_text() or el.get_attribute("aria-label") or "").strip()[:50]
            if refusal:
                run.log(f"Refused click on '{label}': {refusal}")
                return refusal, True
            el.click(timeout=10_000)
            page.wait_for_timeout(800)  # let modals animate in
            run.log(f"Clicked [{args['element_id']}] '{label or el.get_attribute('aria-label') or el.get_attribute('class') or ''}'"
                    + (f" - {args['thought']}" if args.get("thought") else ""))
            return "clicked", False

        if name == "fill":
            field_name = args["patient_field"]
            el.fill(getattr(patient, field_name), timeout=10_000)
            run.log(f"Filled {field_name}")
            return f"filled {field_name}", False
    except Exception as e:  # noqa: BLE001 - surface to the agent so it can recover
        return f"error: {type(e).__name__}: {str(e)[:150]}", True
    return f"unknown tool {name}", True
