"""Sanity-check the Gemini setup: a structured call through the same path the app uses.

    python scripts/check_llm.py
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pydantic import BaseModel  # noqa: E402

from app import llm  # noqa: E402


class Age(BaseModel):
    age_years: int | None


async def main():
    print(f"model={llm.MODEL} thinking={llm.THINKING}")
    usage = llm.Usage()
    out = await llm.structured("Extract the patient's age.", "A 52 year old woman with asthma.", Age, usage)
    print("structured:", out, usage.as_dict())


asyncio.run(main())
