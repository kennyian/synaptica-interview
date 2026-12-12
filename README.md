# Clinical trial matcher

Describe a patient in plain language and get recruiting ClinicalTrials.gov trials they may qualify for, then ask
questions about any of those trials. How it works: [TECHNICAL.md](TECHNICAL.md).

## Getting it running

You need Python 3.11+ and a Gemini API key (free from [Google AI Studio](https://aistudio.google.com/apikey)).

1. Install the dependencies:
   ```powershell
   pip install -r requirements.txt
   python -m playwright install chromium   # only needed for the sign-up agent
   ```
2. Create a file named `.env` in the project folder containing your key:
   ```
   GEMINI_API_KEY=your-key-here
   ```
   Optional: add `MATCHER_MODEL=gemini-3.5-flash-lite` (or another Gemini model) to choose the model.
3. Start the server:
   ```powershell
   python -m uvicorn app.main:app --reload
   ```
4. Open **http://127.0.0.1:8000**.

## Using the app

**Find trials**

1. Describe the patient: condition, age, sex, where they live, treatments so far. For example:
   *"A 34-year-old woman with Fabry disease in Boston who has been on enzyme replacement therapy for two years."*
2. If something important is missing, the app asks. Just reply in the chat and it builds on what you said before.
   Tick **search anyway** to skip the questions and search with what you have.
3. Each result shows how likely the patient is to qualify, why, which criteria they meet, what still needs to be
   confirmed with the study team, and the trial locations. Trials ruled out are listed at the bottom with the reason.
4. Click **New patient** to start over.

**Ask about a trial**

- Click **Ask about this trial** on a result, or mention a trial ID in a message (e.g. *"What does NCT00196742 measure?"*).
- Ask anything, or use the suggested questions (use the ‹ › arrows to see more). Answers come only from the
  trial's official record, take your patient into account, and say when the record doesn't have the answer.
- Click **× back to search** to go back to refining the patient.

**Sign-up agent** (tab at the top)

Enter a trial ID and contact details, and an AI agent opens the trial's UCSF page in a hidden browser, clicks
"I'm interested", fills in the form and stops at the "Are you human?" check. It never submits. You get a screenshot
of the filled form and a step log. It works only for trials listed on clinicaltrials.ucsf.edu. Use made-up
details, because these are real study teams' forms.

**Good to know**

- Every answer shows the model used, its cost and how long it took.
- On a free Gemini key (about 5 requests per minute), a search can take a minute or two because it waits out the limit.
- Conversations are kept in memory, so restarting the server (including `--reload` after a code change) starts fresh.
- This is a screening aid, not medical advice. The study team decides final eligibility.
