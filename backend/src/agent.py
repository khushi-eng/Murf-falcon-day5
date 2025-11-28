import json
import logging
from pathlib import Path
from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    WorkerOptions,
    RoomInputOptions,
    tokenize,
    cli,
    function_tool,
    RunContext,
)

from livekit.plugins import google, murf, deepgram, silero, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from rapidfuzz import fuzz

load_dotenv(".env.local")
logger = logging.getLogger("agent")

FAQ_FILE = Path("shared-data/day5_sdr_faq.json")
LEADS_FILE = Path("shared-data/day5_leads.json")


# ---------------------- Data Helpers ----------------------

def load_faq():
    if FAQ_FILE.exists():
        return json.loads(FAQ_FILE.read_text())
    return []

def save_lead(data):
    existing = []
    if LEADS_FILE.exists():
        existing = json.loads(LEADS_FILE.read_text())
    existing.append(data)
    LEADS_FILE.write_text(json.dumps(existing, indent=2))


# ---------------------- SDR Agent Logic ----------------------

class SDRAgent(Agent):
    def __init__(self):
        super().__init__(
            instructions="""
            You are a warm and friendly Sales Development Representative for Razorpay.

            Your goals:
            1. Greet the user politely.
            2. Ask what brought them here and what they are working on.
            3. Answer company / pricing / product questions only using provided FAQ.
               - If the answer isn’t found, respond: “I don’t have that exact information.”
            4. Collect lead details naturally:
                - Name
                - Company
                - Role
                - Email
                - Use case
                - Team size
                - Timeline
            5. When the user says something like "that's all", "done", "thank you", summarize and close.

            Tone: short, helpful, human, non-robotic.
            """
        )

        self.faq = load_faq()
        self.lead = {
            "name": None,
            "company": None,
            "role": None,
            "email": None,
            "use_case": None,
            "team_size": None,
            "timeline": None,
        }


    # ---------------------- Tools ----------------------

    @function_tool
    async def store_field(self, context: RunContext, field: str, value: str):
        """Store user information (name, email, company, etc.)."""
        field = field.lower().strip()
        if field in self.lead:
            self.lead[field] = value
            return f"Got it — saved {field}."
        return "I don’t recognize that field."

    @function_tool
    async def lookup_faq(self, context: RunContext, question: str):
        """Returns answer from FAQ if similarity > 60%."""
        best = None
        best_score = 0

        for f in self.faq:
            score = fuzz.partial_ratio(question.lower(), f["question"].lower())
            if score > best_score:
                best = f
                best_score = score

        if best_score > 60:
            return best["answer"]
        return "I don’t have that exact information."

    @function_tool
    async def finalize_lead(self, context: RunContext):
        """Save lead in JSON and generate summary."""
        save_lead(self.lead)
        summary = ", ".join([f"{k}: {v}" for k, v in self.lead.items() if v])
        return f"Thanks for your time! Here’s what I captured: {summary}"


# ---------------------- Runtime ----------------------

def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()

async def entrypoint(ctx: JobContext):
    agent = SDRAgent()

    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(model="gemini-2.5-flash"),  # supported model
        tts=murf.TTS(
            voice="en-US-Matthew",
            tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
            style="Conversation",
            text_pacing=True,
        ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
    )

    await session.start(
        agent=agent,
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC()
        ),
    )

    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm)
    )
