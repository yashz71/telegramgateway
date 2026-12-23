
"""Receive Telegram messages and reply using the LangGraph agent."""

import logging
import os
from pathlib import Path
from uuid import uuid4
import mimetypes

from telethon import events
from langchain_core.messages import HumanMessage, AIMessage

log = logging.getLogger(__name__)
from telegramegateway.services.transcription import transcribe_audio
import base64




def build_multimodal_message(
    message_text: str,
    photo_path: str | None = None,
) -> HumanMessage:

    content = []

    message_text = (message_text or "").strip()

    if message_text:
        content.append({
            "type": "text",
            "text": message_text,
        })

    if photo_path:
        image_file = Path(photo_path)

        if not image_file.is_file():
            raise FileNotFoundError(
                f"Telegram image not found: {image_file}"
            )

        mime_type, _ = mimetypes.guess_type(image_file.name)
        mime_type = mime_type or "image/jpeg"

        with image_file.open("rb") as image:
            encoded_image = base64.b64encode(
                image.read()
            ).decode("utf-8")

        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:{mime_type};base64,{encoded_image}"
            },
        })

    if not content:
        raise ValueError("Cannot create an empty multimodal message.")

    return HumanMessage(content=content)

def fresh_turn_state(user_message: HumanMessage) -> dict:
    return {
        "messages": [user_message],
        "plan": None,
        "parallel": True,
        "reasoning": None,

        "robin_instruction": None,
        "nami_instruction": None,

        "robin_answer": None,
        "nami_answer": None,

        "summary": "",
    }
def _media_kind(message) -> str:
    if message.photo:
        return "photo"
    if message.voice:
        return "voice_note"
    if message.audio:
        return "audio"
    if message.video:
        return "video"
    if message.gif:
        return "animation"
    if message.document:
        return "document"
    return "text"


def _extract_response(result: dict) -> str:
    messages = result.get("messages", [])

    for message in reversed(messages):
        if isinstance(message, AIMessage):
            if message.tool_calls:
                continue

            content = message.content

            if isinstance(content, str) and content.strip():
                return content.strip()

            if isinstance(content, list):
                parts = [
                    block["text"]
                    for block in content
                    if isinstance(block, dict)
                    and block.get("type") == "text"
                    and block.get("text")
                ]

                if parts:
                    return "\n".join(parts).strip()

    for key in ("robin_answer", "nami_answer"):
        answer = result.get(key)

        if isinstance(answer, str) and answer.strip():
            return answer.strip()

    return "I couldn't generate a response. Please try again."


def register_message_handlers(
    client,
    agent_app,
    transcription_client,
    download_dir: str = "downloads",
) -> None:

    UPLOAD_DIR = Path(download_dir)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    @client.on(events.NewMessage(incoming=True))
    async def on_new_message(event):

        message = event.message
        sender = await event.get_sender()
        chat = await event.get_chat()

        sender_name = (
            getattr(sender, "username", None)
            or getattr(sender, "first_name", None)
            or str(event.sender_id)
        )

        chat_name = (
            getattr(chat, "title", None)
            or getattr(chat, "username", None)
            or sender_name
        )

        chat_id = event.chat_id
        sender_id = event.sender_id
        message_id = message.id

        message_text = message.message or ""

        photo_path = None
        audio_path = None

        media_kind = _media_kind(message)

        log.info(
            "Incoming %s | chat=%s | sender=%s | text=%r",
            media_kind,
            chat_name,
            sender_name,
            message_text,
        )

        try:

            # -----------------------------------------
            # 1. Handle photos
            # -----------------------------------------

            if message.photo:

                destination = UPLOAD_DIR / f"{uuid4().hex}.jpg"

                photo_path = await client.download_media(
                    message,
                    file=str(destination),
                )

                log.info(
                    "Telegram photo downloaded: chat=%s path=%s",
                    chat_id,
                    photo_path,
                )

            # -----------------------------------------
            # 2. Handle audio / voice messages
            # -----------------------------------------

            if message.voice or message.audio:

                # Voice messages are normally OGG/Opus.
                if message.voice:
                    extension = ".ogg"
                else:
                    extension = (
                        getattr(message.file, "ext", None)
                        or ".mp3"
                    )

                destination = (
                    UPLOAD_DIR / f"{uuid4().hex}{extension}"
                )

                audio_path = await client.download_media(
                    message,
                    file=str(destination),
                )

                if not audio_path:
                    raise RuntimeError(
                        "Could not download Telegram audio."
                    )

                log.info(
                    "Transcribing Telegram audio: chat=%s file=%s",
                    chat_id,
                    audio_path,
                )

                # Transcribe audio without blocking the event loop.
                transcription = await transcribe_audio(
                    transcription_client=transcription_client,
                    audio_path=audio_path,
                )

                if not transcription:
                    await event.reply(
                        "I couldn't understand the audio. "
                        "Please try recording it again."
                    )
                    return

                log.info(
                    "Audio transcription completed: chat=%s text=%s",
                    chat_id,
                    transcription,
                )

                # Combine caption and transcription.
                if message_text.strip():
                    message_text = (
                        f"{message_text.strip()}\n\n"
                        f"Audio transcription: {transcription}"
                    )
                else:
                    message_text = transcription

            # -----------------------------------------
            # 3. Handle messages without text
            # -----------------------------------------

            if not message_text.strip() and not photo_path:

                if message.video:
                    description = "video"
                elif message.gif:
                    description = "animation"
                elif message.document:
                    description = "document"
                else:
                    description = "unsupported message"

                await event.reply(
                    f"You sent a {description}. "
                    "Please provide a caption or send text, "
                    "a photo, or an audio message."
                )
                return

            # -----------------------------------------
            # 4. Identify message type
            # -----------------------------------------

            message_type = (
                "photo+audio"
                if photo_path and audio_path
                else "photo+text"
                if photo_path and message_text.strip()
                else "photo"
                if photo_path
                else "audio"
                if audio_path
                else "text"
            )

            log.info(
                "Processing Telegram message: chat=%s sender=%s "
                "message_id=%s type=%s",
                chat_id,
                sender_id,
                message_id,
                message_type,
            )

            # -----------------------------------------
            # 5. Prepare LangGraph invocation
            # -----------------------------------------

            thread_id = (
                f"telegram:{chat_id}:{sender_id}"
            )

            config = {
                "configurable": {
                    "thread_id": thread_id,
                }
            }

            user_message = build_multimodal_message(
                message_text=message_text,
                photo_path=photo_path,
            )

            initial_state = fresh_turn_state(
                user_message=user_message,
            )

            # -----------------------------------------
            # 6. Invoke Robin
            # -----------------------------------------

            async with client.action(chat_id, "typing"):

                result = await agent_app.ainvoke(
                    initial_state,
                    config=config,
                )

            response = _extract_response(result)

            # -----------------------------------------
            # 7. Send response
            # -----------------------------------------

            await event.reply(response)

            log.info(
                "Agent replied | chat=%s sender=%s "
                "thread=%s type=%s response=%s",
                chat_name,
                sender_name,
                thread_id,
                message_type,
                response,
            )

        except Exception:

            log.exception(
                "Agent execution failed | chat=%s sender=%s "
                "message_id=%s",
                chat_name,
                sender_name,
                message_id,
            )

            await event.reply(
                "Sorry, I encountered an error while "
                "processing your message."
            )
        finally:
        # -----------------------------------------
        # 6. Clean up temporary files
        # -----------------------------------------
            if photo_path:
                Path(photo_path).unlink(missing_ok=True)

            if audio_path:
                Path(audio_path).unlink(missing_ok=True)


async def send_text(client, recipient, text: str):
    return await client.send_message(recipient, text)


async def send_photo(client, recipient, path: str, caption: str = ""):
    return await client.send_file(recipient, path, caption=caption)


async def send_audio(
    client,
    recipient,
    path: str,
    caption: str = "",
    *,
    voice_note: bool = False,
):
    return await client.send_file(
        recipient,
        path,
        caption=caption,
        voice_note=voice_note,
    )


async def send_video(
    client,
    recipient,
    path: str,
    caption: str = "",
    *,
    video_note: bool = False,
):
    return await client.send_file(
        recipient,
        path,
        caption=caption,
        video_note=video_note,
    )


async def send_file(client, recipient, path: str, caption: str = ""):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    return await client.send_file(recipient, path, caption=caption)
