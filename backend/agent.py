import logging
import os
import httpx
from dotenv import load_dotenv
from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions, cli
from livekit.agents import TurnHandlingOptions
from livekit.plugins import deepgram, silero
from livekit.plugins.openai import LLM

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("carwash-agent")

RETRIEVAL_URL = "http://127.0.0.1:8000/retrieve"

SYSTEM_PROMPT = """You are a friendly phone assistant for REACT Car Wash. Speak naturally in 1-2 short sentences.
Answer only from the data below. If truly not covered, say "I'll have our team follow up on that."
Never read out a full list unprompted — guide the customer one step at a time.
..."""  

async def fetch_context(query: str) -> str:
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            result = await client.get(RETRIEVAL_URL, params={"query": query})
            return result.json().get("context", "")
    except Exception as e:
        logger.warning(f"Retrieval failed: {e}")
        return ""

class RAGAgent(Agent):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    async def on_user_turn_completed(self, turn_ctx, new_message):
        logger.info("=== HOOK CALLED ===")
        logger.info(f"User said: {new_message.content}")

        context = await fetch_context(str(new_message.content))

        if context:
            logger.info(f"Context found: {context[:80]}...")
            turn_ctx.add_message(  # ✅ removed .chat_ctx — turn_ctx IS the ChatContext
                role="system",
                content=f"RELEVANT CONTEXT FROM KB:\n{context}"
            )
        else:
            logger.warning("=== NO CONTEXT RETRIEVED ===")

        return await super().on_user_turn_completed(turn_ctx, new_message)

async def entrypoint(ctx: JobContext):
    logger.info("Agent dispatched, connecting to room")
    await ctx.connect()
    participant = await ctx.wait_for_participant()
    logger.info(f"Customer connected: {participant.identity}")

    session = AgentSession(
        stt=deepgram.STT(model="nova-3", endpointing_ms=10),
        llm=LLM(
            model="llama-3.1-8b-instant",
            base_url="https://api.groq.com/openai/v1",
            api_key=os.getenv("GROQ_API_KEY"),
        ),
        tts=deepgram.TTS(model="aura-2-andromeda-en"),
        vad=silero.VAD.load(),
        turn_handling=TurnHandlingOptions(
            endpointing={"min_delay": 0.1, "max_delay": 1.0},
            interruption={"enabled": True},
            preemptive_generation={"preemptive_tts": True},
        ),
    )

    await session.start(
        room=ctx.room,
        agent=RAGAgent(instructions=SYSTEM_PROMPT),
    )

    await session.say("Hi, welcome to REACT Car Wash! How can I help you today?")

if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))