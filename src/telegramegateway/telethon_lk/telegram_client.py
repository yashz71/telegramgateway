
"""Telegram user client with LangGraph agent and LiveKit bridge."""

import asyncio
import logging
import os
from contextlib import AsyncExitStack
from pathlib import Path

from dotenv import load_dotenv
from telethon import TelegramClient

# Load environment before application imports.
load_dotenv()

from messaging import register_message_handlers
from calls import TelegramLiveKitBridge

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from telegramegateway.agent.utils.workflow import build_workflow
from telegramegateway.agent.utils.nami.workflow import build_nami

from telegramegateway.agent.utils.robin.workflow import build_robin
from telegramegateway.agent.startup.mcp_robin import initialize_mcp_robin
from telegramegateway.agent.utils.config import NEON_DATABASE_URL

from telegramegateway.services.transcription import create_transcription_client


API_ID = int(os.environ["TG_API_ID"])
API_HASH = os.environ["TG_API_HASH"]
PHONE_NUMBER = os.environ["TG_PHONE_NUMBER"]

SESSION_NAME = os.getenv("TG_SESSION_NAME", "telegram_user")
DOWNLOAD_DIR = os.getenv("TG_DOWNLOAD_DIR", "downloads")


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


def build_client() -> TelegramClient:
    return TelegramClient(
        SESSION_NAME,
        API_ID,
        API_HASH,
    )


async def initialize_agent(stack: AsyncExitStack):
    """Initialize MCP, PostgreSQL and the LangGraph workflow."""

    logger.info("Initializing MCP Robin...")

    mcp_robin = await initialize_mcp_robin()

    logger.info("MCP Robin initialized.")

    # Initialize PostgreSQL checkpointer.
    if not NEON_DATABASE_URL:
        raise RuntimeError("NEON_DATABASE_URL is missing.")

    langgraph_db_url = NEON_DATABASE_URL.replace(
        "postgresql+psycopg://",
        "postgresql://",
    )

    logger.info("Connecting to PostgreSQL...")

    saver = await stack.enter_async_context(
        AsyncPostgresSaver.from_conn_string(langgraph_db_url)
    )

    await saver.setup()

    logger.info("PostgreSQL checkpointer initialized.")

    # Build the existing agent architecture.
    logger.info("Building Nami...")

    nami = build_nami()

    logger.info("Building Robin...")

    robin = build_robin(
        mcp_robin["tool_node"]
    )

    logger.info("Building supervisor workflow...")

    workflow = build_workflow(
        robin,
        nami,
    )

    agent_app = workflow.compile(
        checkpointer=saver
    )

    logger.info("LangGraph agent initialized successfully.")

    return agent_app

async def main():

    Path(DOWNLOAD_DIR).mkdir(
        parents=True,
        exist_ok=True,
    )

    client = build_client()

    bridge = None

    async with AsyncExitStack() as stack:

        try:
            # 1. Initialize LangGraph agent.
            agent_app = await initialize_agent(stack)

            # 2. Initialize Azure transcription client.
            transcription_client = create_transcription_client()

            logger.info(
                "Azure transcription client initialized."
            )

            # 3. Connect Telegram user account.
            logger.info("Connecting to Telegram...")

            await client.start(
                phone=PHONE_NUMBER
            )

            me = await client.get_me()

            logger.info(
                "Signed in as %s (user_id=%s, bot=%s)",
                me.username or me.first_name,
                me.id,
                me.bot,
            )

            if me.bot:
                raise RuntimeError(
                    "This project requires a real Telegram user account."
                )

            # 4. Register incoming message handler.
            register_message_handlers(
                client=client,
                agent_app=agent_app,
                transcription_client=transcription_client,
                download_dir=DOWNLOAD_DIR,
            )

            logger.info(
                "Telegram AI message handler registered."
            )

            # 5. Start Telegram -> LiveKit bridge.
            bridge = TelegramLiveKitBridge(client)

            await bridge.start()

            logger.info(
                "Telegram messaging, LangGraph agent and "
                "LiveKit bridge are running."
            )

            # 6. Keep application running.
            await client.run_until_disconnected()

        finally:

            if bridge:
                await bridge.close()

            if client.is_connected():
                await client.disconnect()

            logger.info("Telegram client disconnected.")

if __name__ == "__main__":
    asyncio.run(main())
