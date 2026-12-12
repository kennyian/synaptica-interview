"""FastAPI service exposing POST /match."""
from __future__ import annotations

import asyncio
import os
import uuid

from fastapi import Body, FastAPI, HTTPException, Path
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import trial_chat as trial_chat_mod
from .apply_agent import Patient, run_apply
from .ctgov import TrialNotFound
from .matcher import match

app = FastAPI(title="Clinical trial matcher")

# In-memory conversation store: session_id -> list of patient messages.
SESSIONS: dict[str, list[str]] = {}


class MatchRequest(BaseModel):
    description: str = Field(min_length=1, description="Patient description, or an answer to a clarifying question.")
    session_id: str | None = Field(None, description="Pass the session_id from a previous response to continue the conversation.")
    skip_questions: bool = Field(False, description="Search even if age/sex are missing.")


@app.post("/match")
async def match_endpoint(req: MatchRequest) -> dict:
    if req.session_id and req.session_id not in SESSIONS:
        raise HTTPException(404, "unknown session_id")
    sid = req.session_id or str(uuid.uuid4())
    turns = SESSIONS.setdefault(sid, [])
    turns.append(req.description.strip())
    # Re-extract from the whole conversation so later answers refine earlier facts.
    description = turns[0] if len(turns) == 1 else "\n".join(f"Turn {i + 1}: {t}" for i, t in enumerate(turns))
    result = await match(description, skip_questions=req.skip_questions)
    return {"session_id": sid, **result}


class PatientContact(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
    phone: str = Field(pattern=r"^[\d\s()+.-]{7,20}$")


class ApplyRequest(BaseModel):
    trial_id: str = Field(pattern=r"^NCT\d{8}$", examples=["NCT00196742"])
    patient: PatientContact


@app.post("/apply")
async def apply_endpoint(req: ApplyRequest) -> dict:
    """Open the trial's sign-up page server-side, fill the interest form, stop at the human check.
    Never submits. Returns status, a PNG screenshot (base64) for the patient to review, and a step log."""
    # Playwright's sync API runs in a worker thread: keeps the event loop free and avoids
    # Windows event-loop subprocess issues under uvicorn.
    return await asyncio.to_thread(run_apply, req.trial_id, Patient(**req.patient.model_dump()))


class TrialQuestion(BaseModel):
    question: str = Field(min_length=1, max_length=2000, examples=["What happens during the study, and how long does it last?"])
    chat_id: str | None = Field(None, description="From a previous answer, to ask follow-ups about the same trial.")
    match_session_id: str | None = Field(None, description="session_id from /match, so answers can consider the patient.")


@app.post("/trials/{nct_id}/chat")
async def trial_chat(nct_id: str = Path(pattern=r"^NCT\d{8}$", examples=["NCT00196742"]),
                     req: TrialQuestion = Body(...)) -> dict:
    """Ask questions about one trial. Answers come only from its ClinicalTrials.gov record, cite the
    record sections used, and say when the record doesn't contain the answer."""
    patient = None
    if req.match_session_id:
        if req.match_session_id not in SESSIONS:
            raise HTTPException(404, "unknown match_session_id")
        patient = "\n".join(SESSIONS[req.match_session_id])
    try:
        return await trial_chat_mod.ask(nct_id, req.question.strip(), req.chat_id, patient)
    except (trial_chat_mod.ChatNotFound, TrialNotFound) as e:
        raise HTTPException(404, str(e))
    except trial_chat_mod.ChatTrialMismatch as e:
        raise HTTPException(409, str(e))


@app.get("/", include_in_schema=False)
async def ui() -> FileResponse:
    """Simple browser UI for trying /match and /apply."""
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "index.html"))


@app.get("/health")
async def health() -> dict:
    return {"ok": True}
