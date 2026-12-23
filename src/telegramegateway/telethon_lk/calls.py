"""Bridge incoming Telegram *voice* calls to a LiveKit room running Robin.

Telethon handles Telegram MTProto signaling; NTgCalls (>= 3.0.7) handles the
private-call WebRTC/SRTP media; LiveKit carries raw PCM to/from Robin.
Incoming Telegram calls that start as video calls are deliberately declined.

Required environment:
    LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET
    LIVEKIT_AGENT_NAME=robin        (optional, defaults to "robin")

Video: the caller's camera (Telegram → Robin) is forwarded to the LiveKit room as a
camera video track, published when the first frame arrives and unpublished when the
camera stops. The agent must subscribe to video (see README / agent options).
Robin → caller: the first remote VIDEO track in the LiveKit room (e.g. your avatar
worker's track) is sent to the Telegram caller as Robin's camera, starting mid-call
when the first frame arrives.
Calls that START as video calls are still declined; a voice call where the caller
switches the camera on mid-call works.

Telegram account must be a normal user account. Never expose the .session file.

NTgCalls 3.x facts this module relies on (checked against ntgcalls 3.0.7):
  * every NTgCalls method returns an *asyncio Future* created with
    asyncio.get_event_loop(), so they must be CALLED on the event-loop thread
    (never from a plain thread, never from run_in_executor) and awaited;
  * create_p2p_call() resolves to None -> the NTgCalls id is the Telegram user id;
  * init_exchange() resolves to bytes (g_b);
  * the only signaling-input method is send_signaling_data();
  * To SEND video, set_stream_sources(CAPTURE) again with camera=VideoDescription and
    push I420 frames with send_external_frame(CAMERA, data, FrameData(ts, rot, w, h)).
    This works mid-call without disturbing audio and the frame size is preserved.
  * Caller video arrives in on_frames as (PLAYBACK, CAMERA) when PLAYBACK includes a
    camera=VideoDescription(EXTERNAL, ...): raw I420, len == w*h*3/2, with
    frame.frame_data.width/height/rotation set per frame (verified in loopback).
  * BOTH directions use MediaDescription.microphone: CAPTURE = the microphone we
    send, PLAYBACK = the remote peer's microphone we receive. Received frames
    arrive in on_frames tagged (PLAYBACK, MICROPHONE). Using speaker= for PLAYBACK
    silently yields no frames at all (verified with two NTgCalls instances
    looped back locally).
"""
from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import functools
import inspect
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

from telethon import events, types
from telethon.tl.functions.messages import GetDhConfigRequest
from telethon.tl.functions.phone import (
    AcceptCallRequest,
    DiscardCallRequest,
    SendSignalingDataRequest,
)

log = logging.getLogger(__name__)

SAMPLE_RATE = 48_000
CHANNELS = 1
FRAME_MS = 10
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000   # 480 samples = 10 ms
FRAME_BYTES = FRAME_SAMPLES * 2 * CHANNELS       # signed int16 little-endian
# 0x0 = "keep the caller's native resolution". Any other size makes NTgCalls
# STRETCH received frames to it (no letterboxing; verified in loopback), which would
# squash a portrait phone camera.
VIDEO_WIDTH = 0
VIDEO_HEIGHT = 0
VIDEO_FPS = 30
OUT_QUEUE_FRAMES = 250                           # 2.5 s of Robin audio buffered max
STATS_EVERY_TICKS = 500                          # log counters every ~5 s
MAX_SEND_ERRORS = 20                             # consecutive send failures before giving up


def _env(name: str, default: str | None = None) -> str:
    value = os.getenv(name, default)
    if value is None or value == "":
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _pcm_frame(raw: bytes):
    """Build a LiveKit mono PCM frame from NTgCalls int16 PCM bytes (any length)."""
    from livekit import rtc

    bytes_per_sample = 2 * CHANNELS
    if not raw or len(raw) % bytes_per_sample:
        raise ValueError(f"Bad PCM chunk length: {len(raw)}")
    return rtc.AudioFrame(
        data=raw,
        sample_rate=SAMPLE_RATE,
        num_channels=CHANNELS,
        samples_per_channel=len(raw) // bytes_per_sample,
    )


@dataclass
class CallSession:
    call_id: int
    access_hash: int
    telegram_user_id: int
    ntg_id: int
    room_name: str

    # call state
    signaling_ready: bool = False
    p2p_started: bool = False
    connected: bool = False
    closing: bool = False
    pending_signaling: list[bytes] = field(default_factory=list)

    # LiveKit side
    livekit_room: Any = None
    livekit_audio_source: Any = None
    livekit_task: asyncio.Task | None = None
    inbound_audio_queue: asyncio.Queue | None = None
    inbound_task: asyncio.Task | None = None
    outbound_tasks: set = field(default_factory=set)

    # Robin -> Telegram audio. Only touched from the event-loop thread.
    outbound_queue: collections.deque = field(
        default_factory=lambda: collections.deque(maxlen=OUT_QUEUE_FRAMES)
    )
    pacer_task: asyncio.Task | None = None
    send_errors: int = 0

    # diagnostics
    frames_in: int = 0       # Telegram -> us
    frames_out: int = 0      # us -> Telegram
    signaling_in: int = 0    # Telegram -> NTgCalls
    signaling_out: int = 0   # NTgCalls -> Telegram
    livekit_ready: asyncio.Event = field(default_factory=asyncio.Event)
    video_source: Any = None          # rtc.VideoSource once the camera track is live
    video_track: Any = None
    video_publication: Any = None
    video_starting: bool = False
    video_frames: int = 0             # caller camera frames received
    video_dropped: int = 0
    avatar_started: bool = False     # a LiveKit video track is being forwarded to Telegram
    video_out_size: tuple | None = None
    video_out_frames: int = 0        # Robin camera frames sent to Telegram
    video_out_errors: int = 0
    cb_counts: dict = field(default_factory=dict)   # on_frames callbacks by (mode, device)
    remote_state: str = "?"                          # last on_remote_source_change state


class TelegramLiveKitBridge:
    """Auto-answer Telegram voice calls and bridge both audio directions to Robin."""

    def __init__(self, telegram_client):
        try:
            import ntgcalls
            from livekit import api, rtc
        except ImportError as exc:
            raise RuntimeError(
                "Install call bridge dependencies: uv add 'ntgcalls>=3.0.7' livekit livekit-api"
            ) from exc

        self.client = telegram_client
        self.ntgcalls = ntgcalls
        self.api = api
        self.rtc = rtc
        self.livekit_url = _env("LIVEKIT_URL")
        self.livekit_key = _env("LIVEKIT_API_KEY")
        self.livekit_secret = _env("LIVEKIT_API_SECRET")
        self.agent_name = os.getenv("LIVEKIT_AGENT_NAME", "robin")

        self._loop: asyncio.AbstractEventLoop | None = None
        self._ntg: Any = None  # created in start(), on the running loop
        self._sessions_by_call: dict[int, CallSession] = {}
        self._sessions_by_user: dict[int, CallSession] = {}
        self._sessions_by_ntg: dict[int, CallSession] = {}
        self._closed = False

    # ------------------------------------------------------------------ lifecycle

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._ntg = self.ntgcalls.NTgCalls()
        self._register_ntg_callbacks()
        self.client.add_event_handler(
            self._on_phone_call, events.Raw(types.UpdatePhoneCall)
        )
        self.client.add_event_handler(
            self._on_signaling_data, events.Raw(types.UpdatePhoneCallSignalingData)
        )
        log.info(
            "Telegram → LiveKit call bridge ready (agent=%s, ntgcalls=%s)",
            self.agent_name,
            getattr(self.ntgcalls, "__version__", "?"),
        )

    async def close(self) -> None:
        self._closed = True
        for session in list(self._sessions_by_call.values()):
            await self._discard_call(
                session.call_id, session.access_hash, types.PhoneCallDiscardReasonHangup()
            )
            await self._cleanup_session(session)
        self._sessions_by_call.clear()
        self._sessions_by_user.clear()
        self._sessions_by_ntg.clear()
        try:
            self.client.remove_event_handler(self._on_phone_call)
            self.client.remove_event_handler(self._on_signaling_data)
        except Exception:
            pass

    # ------------------------------------------------------------------ NTgCalls glue

    async def _ntg_call(self, method, *args, timeout: float = 12.0, **kwargs):
        """Call an NTgCalls method on the event-loop thread and await its result.

        NTgCalls 3.x returns an asyncio Future bound to the loop that was current
        when the method was called, so this must run on the loop thread.
        """
        result = method(*args, **kwargs)
        if isinstance(result, concurrent.futures.Future):
            result = asyncio.wrap_future(result)
        if inspect.isawaitable(result):
            return await asyncio.wait_for(result, timeout=timeout)
        return result

    def _register_ntg_callbacks(self) -> None:
        """NTgCalls invokes these from native threads: only hop onto the loop."""

        def on_signaling_data(ntg_id: int, data: bytes):
            session = self._sessions_by_ntg.get(ntg_id)
            if session is None or self._loop is None:
                log.warning("NTgCalls signaling for unknown ntg_id=%s dropped", ntg_id)
                return
            asyncio.run_coroutine_threadsafe(
                self._send_signaling(session, bytes(data)), self._loop
            )

        def on_frames(ntg_id, mode, device, frames):
            try:
                session = self._sessions_by_ntg.get(ntg_id)
                if session is None or self._loop is None:
                    return
                key = (getattr(mode, "name", str(mode)), getattr(device, "name", str(device)))
                self._loop.call_soon_threadsafe(self._count_frame_cb, session, key, len(frames))

                # Caller's camera (PLAYBACK/CAMERA): raw I420 + per-frame geometry.
                if device == self.ntgcalls.StreamDevice.CAMERA:
                    if mode != self.ntgcalls.StreamMode.PLAYBACK:
                        return
                    for frame in frames:
                        fd = frame.frame_data
                        rot = getattr(getattr(fd, "rotation", None), "name", "VIDEO_ROTATION_0")
                        self._loop.call_soon_threadsafe(
                            self._put_video_frame, session, bytes(frame.data),
                            int(fd.width), int(fd.height), rot,
                        )
                    return
                if device == self.ntgcalls.StreamDevice.SCREEN:
                    return  # screen sharing is not bridged

                # Caller audio = PLAYBACK mode / SPEAKER device. Never forward
                # CAPTURE/MICROPHONE frames: that would be Robin's own voice.
                is_incoming = (
                    mode == self.ntgcalls.StreamMode.PLAYBACK
                    or device == self.ntgcalls.StreamDevice.SPEAKER
                )
                if not is_incoming or session.inbound_audio_queue is None:
                    return
                for frame in frames:
                    raw = bytes(frame.data)
                    if raw:
                        self._loop.call_soon_threadsafe(self._put_inbound_frame, session, raw)
            except Exception:
                log.exception("on_frames callback failed")

        def on_remote_source_change(ntg_id, source):
            state = getattr(getattr(source, "state", None), "name", str(getattr(source, "state", "?")))
            dev = getattr(getattr(source, "device", None), "name", "?")
            log.info("Remote source change: device=%s state=%s ssrc=%s", dev, state, getattr(source, "ssrc", "?"))
            session = self._sessions_by_ntg.get(ntg_id)
            if session is not None and self._loop is not None:
                self._loop.call_soon_threadsafe(self._handle_remote_source, session, dev, state)

        def on_stream_end(ntg_id, stream_type, device):
            log.info(
                "NTgCalls stream ended: type=%s device=%s (ntg_id=%s)",
                getattr(stream_type, "name", stream_type), getattr(device, "name", device), ntg_id,
            )

        def on_connection_change(ntg_id: int, info):
            state = getattr(info, "state", info)
            name = getattr(state, "name", str(state)).split(".")[-1].upper()
            kind = getattr(getattr(info, "kind", None), "name", None)
            log.info("Telegram call transport state: %s kind=%s (ntg_id=%s)", name, kind, ntg_id)
            session = self._sessions_by_ntg.get(ntg_id)
            if session is None or self._loop is None:
                return
            self._loop.call_soon_threadsafe(self._handle_transport_state, session, name)

        self._ntg.on_signaling_data(on_signaling_data)
        self._ntg.on_frames(on_frames)
        self._ntg.on_connection_change(on_connection_change)
        self._ntg.on_remote_source_change(on_remote_source_change)
        self._ntg.on_stream_end(on_stream_end)

    def _handle_transport_state(self, session: CallSession, name: str) -> None:
        """Runs on the loop thread."""
        if session.closing:
            return
        if name == "CONNECTED":
            if not session.connected:
                session.connected = True
                asyncio.create_task(self._activate_media(session))
        elif name in ("FAILED", "TIMEOUT", "CLOSED"):
            log.error(
                "Telegram media transport %s for call %s (signaling in=%d out=%d)",
                name, session.call_id, session.signaling_in, session.signaling_out,
            )
            asyncio.create_task(self._hangup(session, types.PhoneCallDiscardReasonDisconnect()))

    def _handle_remote_source(self, session: CallSession, device: str, state: str) -> None:
        """Runs on the loop thread."""
        session.remote_state = f"{device}:{state}"
        if session.closing or device != "CAMERA":
            return
        if state == "ACTIVE":
            asyncio.create_task(self._camera_watchdog(session))
        else:
            # Camera paused/stopped: take the video track down. It is re-published
            # automatically when the next frame arrives.
            asyncio.create_task(self._stop_video_track(session))

    async def _camera_watchdog(self, session: CallSession) -> None:
        """If the camera is ACTIVE but no frames show up, re-attach the video sink."""
        before = session.video_frames
        await asyncio.sleep(1.5)
        if session.closing or session.video_frames > before:
            return
        try:
            await self._ntg_call(
                self._ntg.set_stream_sources,
                session.ntg_id,
                self.ntgcalls.StreamMode.PLAYBACK,
                self._media(receive_video=True),
                timeout=5.0,
            )
            log.info("Camera ACTIVE but no frames yet: re-applied PLAYBACK with camera")
        except Exception as exc:
            log.warning("Re-applying PLAYBACK with camera failed: %r", exc)

    def _put_video_frame(self, session: CallSession, raw: bytes, w: int, h: int, rot: str) -> None:
        """Caller camera frame → LiveKit video track (loop thread)."""
        if session.closing:
            return
        if w <= 0 or h <= 0 or w % 2 or h % 2 or len(raw) != w * h * 3 // 2:
            session.video_dropped += 1
            if session.video_dropped in (1, 100):
                log.warning("Dropping malformed video frame: %dx%d, %d bytes (expected I420 %d)",
                            w, h, len(raw), w * h * 3 // 2)
            return
        session.video_frames += 1
        if session.video_frames == 1:
            log.info("First video frame from Telegram caller: %dx%d rotation=%s", w, h, rot)
        if session.video_source is None:
            if not session.video_starting:
                session.video_starting = True
                asyncio.create_task(self._start_video_track(session, w, h))
            return  # track not live yet: drop until it is
        try:
            frame = self.rtc.VideoFrame(w, h, self.rtc.VideoBufferType.I420, raw)
            rotation = getattr(self.rtc.VideoRotation, rot, self.rtc.VideoRotation.VIDEO_ROTATION_0)
            session.video_source.capture_frame(
                frame, timestamp_us=time.monotonic_ns() // 1000, rotation=rotation
            )
        except Exception:
            session.video_dropped += 1
            if session.video_dropped in (1, 100):
                log.exception("Could not push video frame to LiveKit")

    async def _start_video_track(self, session: CallSession, w: int, h: int) -> None:
        try:
            # The room may still be connecting when the first frame arrives.
            await asyncio.wait_for(session.livekit_ready.wait(), timeout=20.0)
            if session.closing or session.livekit_room is None:
                return
            source = self.rtc.VideoSource(w, h)
            track = self.rtc.LocalVideoTrack.create_video_track("telegram-caller-camera", source)
            publication = await session.livekit_room.local_participant.publish_track(
                track,
                self.rtc.TrackPublishOptions(source=self.rtc.TrackSource.SOURCE_CAMERA),
            )
            session.video_track = track
            session.video_publication = publication
            session.video_source = source   # set last: frames flow only once published
            log.info("Published caller camera to LiveKit room %s (%dx%d)", session.room_name, w, h)
        except Exception:
            log.exception("Could not publish caller camera to LiveKit")
        finally:
            session.video_starting = False

    async def _stop_video_track(self, session: CallSession) -> None:
        publication, session.video_publication = session.video_publication, None
        session.video_source = None
        session.video_track = None
        if publication is None or session.livekit_room is None or session.closing:
            return
        try:
            await session.livekit_room.local_participant.unpublish_track(publication.sid)
            log.info("Caller camera stopped; unpublished video track")
        except Exception:
            log.debug("Could not unpublish video track", exc_info=True)

    @staticmethod
    def _count_frame_cb(session: CallSession, key: tuple, n: int) -> None:
        if not session.cb_counts:
            log.info("First on_frames callback: mode=%s device=%s frames=%d", key[0], key[1], n)
        session.cb_counts[key] = session.cb_counts.get(key, 0) + 1

    @staticmethod
    def _put_inbound_frame(session: CallSession, raw: bytes) -> None:
        q = session.inbound_audio_queue
        if q is None:
            return
        session.frames_in += 1
        if session.frames_in == 1:
            log.info("First audio frame from Telegram caller (%d bytes)", len(raw))
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(raw)
        except asyncio.QueueFull:
            pass

    # ------------------------------------------------------------------ Telegram updates

    async def _on_phone_call(self, update) -> None:
        call = getattr(update, "phone_call", None)
        if call is None:
            return
        try:
            if isinstance(call, types.PhoneCallRequested):
                await self._accept_voice_call(call)
            elif isinstance(call, types.PhoneCall):
                await self._connect_confirmed_call(call)
            elif isinstance(call, types.PhoneCallDiscarded):
                session = self._sessions_by_call.get(call.id)
                if session:
                    reason = type(getattr(call, "reason", None)).__name__
                    log.info(
                        "Telegram call ended: %s (reason=%s, frames in=%d out=%d)",
                        call.id, reason, session.frames_in, session.frames_out,
                    )
                    await self._cleanup_session(session)
        except Exception:
            log.exception("Unhandled error while processing phone call update")

    async def _accept_voice_call(self, call) -> None:
        if bool(getattr(call, "video", False)):
            log.warning("Incoming Telegram video call %s declined: video bridge is not enabled", call.id)
            await self._discard_call(call.id, call.access_hash, types.PhoneCallDiscardReasonHangup())
            return
        if call.id in self._sessions_by_call:
            return
        log.info("Incoming Telegram voice call from user_id=%s", call.admin_id)

        session = CallSession(
            call_id=call.id,
            access_hash=call.access_hash,
            telegram_user_id=call.admin_id,
            ntg_id=int(call.admin_id),   # NTgCalls id == Telegram user id for p2p calls
            room_name=f"telegram-{call.id}",
            inbound_audio_queue=asyncio.Queue(maxsize=100),
        )
        # Register before touching NTgCalls so early callbacks can find the session.
        self._sessions_by_call[call.id] = session
        self._sessions_by_user[call.admin_id] = session
        self._sessions_by_ntg[session.ntg_id] = session

        try:
            # Drop any stale NTgCalls connection left by a previous crashed call.
            try:
                await self._ntg_call(self._ntg.stop, session.ntg_id, timeout=2.0)
            except Exception:
                pass

            await self._ntg_call(self._ntg.create_p2p_call, session.ntg_id)

            # Configure both directions up-front so the transport negotiates audio
            # send AND receive from the very first offer.
            await self._ntg_call(
                self._ntg.set_stream_sources,
                session.ntg_id,
                self.ntgcalls.StreamMode.CAPTURE,
                self._media(),
            )
            await self._ntg_call(
                self._ntg.set_stream_sources,
                session.ntg_id,
                self.ntgcalls.StreamMode.PLAYBACK,
                self._media(receive_video=True),
            )

            dh = await self.client(GetDhConfigRequest(version=0, random_length=256))
            g_b = await self._ntg_call(
                self._ntg.init_exchange,
                user_id=session.ntg_id,
                dh_config=self.ntgcalls.DhConfig(g=dh.g, p=dh.p, random=dh.random),
                ga_hash=call.g_a_hash,
            )
            protocol = self.ntgcalls.NTgCalls.get_protocol()

            await self.client(AcceptCallRequest(
                peer=types.InputPhoneCall(call.id, call.access_hash),
                g_b=bytes(g_b),
                protocol=types.PhoneCallProtocol(
                    min_layer=protocol.min_layer,
                    max_layer=protocol.max_layer,
                    udp_p2p=protocol.udp_p2p,
                    udp_reflector=protocol.udp_reflector,
                    library_versions=list(protocol.library_versions),
                ),
            ))
            log.info("Accepted Telegram call %s; waiting for peer confirmation", call.id)

            # Join LiveKit in the background so the caller is not kept waiting.
            session.livekit_task = asyncio.create_task(self._join_livekit_guarded(session))
        except Exception:
            log.exception("Could not accept Telegram call %s", call.id)
            await self._hangup(session, types.PhoneCallDiscardReasonHangup())

    def _media(self, *, receive_video: bool = False, send_video: tuple[int, int] | None = None):
        """Description for set_stream_sources.

        CAPTURE (we send) and PLAYBACK (we receive the caller's microphone) both
        use the `microphone` slot; the `speaker` slot delivers nothing here.
        receive_video=True also receives the caller's camera (PLAYBACK).
        send_video=(w, h) also sends Robin's camera at that size (CAPTURE).
        """
        desc = self.ntgcalls.AudioDescription(
            media_source=self.ntgcalls.MediaSource.EXTERNAL,
            sample_rate=SAMPLE_RATE,
            channel_count=CHANNELS,
            input="",
            keep_open=True,
        )
        w, h = (VIDEO_WIDTH, VIDEO_HEIGHT) if send_video is None else send_video
        camera = None
        if receive_video or send_video is not None:
            camera = self.ntgcalls.VideoDescription(
                media_source=self.ntgcalls.MediaSource.EXTERNAL,
                width=w,
                height=h,
                fps=VIDEO_FPS,
                input="",
                keep_open=True,
            )
        return self.ntgcalls.MediaDescription(
            microphone=desc, speaker=None, camera=camera, screen=None
        )

    async def _connect_confirmed_call(self, call) -> None:
        session = self._sessions_by_call.get(call.id)
        if not session or session.p2p_started or session.closing:
            return
        session.p2p_started = True
        try:
            await self._ntg_call(
                self._ntg.exchange_keys,
                user_id=session.ntg_id,
                g_a_or_b=bytes(call.g_a_or_b),
                fingerprint=call.key_fingerprint,
            )

            servers = self._build_rtc_servers(call)
            if not servers:
                raise RuntimeError("Telegram did not provide usable WebRTC endpoints")

            # Negotiate with the *peer's* tgcalls versions when Telegram gives them.
            peer_protocol = getattr(call, "protocol", None)
            versions = list(getattr(peer_protocol, "library_versions", None) or [])
            if not versions:
                versions = list(self.ntgcalls.NTgCalls.get_protocol().library_versions)
            custom = getattr(getattr(call, "custom_parameters", None), "data", None)
            p2p_allowed = bool(getattr(call, "p2p_allowed", True))
            log.info(
                "connect_p2p: %d server(s), versions=%s, p2p_allowed=%s, custom_parameters=%s",
                len(servers), versions, p2p_allowed, "yes" if custom else "no",
            )

            await self._ntg_call(
                self._ntg.connect_p2p,
                user_id=session.ntg_id,
                servers=servers,
                versions=versions,
                p2p_allowed=p2p_allowed,
                custom_parameters=custom,
            )

            # Flush any signaling that arrived before the transport existed.
            session.signaling_ready = True
            pending, session.pending_signaling = session.pending_signaling, []
            if pending:
                log.info("Flushing %d queued signaling packet(s)", len(pending))
            for payload in pending:
                await self._relay_signaling(session, payload)

            log.info("connect_p2p done for call %s; waiting for transport CONNECTED", call.id)
        except Exception:
            log.exception("Failed to establish media for Telegram call %s", call.id)
            await self._hangup(session, types.PhoneCallDiscardReasonDisconnect())

    async def _activate_media(self, session: CallSession) -> None:
        """Runs once the transport reports CONNECTED."""
        for name in ("unmute", "resume"):
            try:
                await self._ntg_call(getattr(self._ntg, name), session.ntg_id, timeout=3.0)
            except Exception as exc:
                log.warning("NTgCalls %s() failed: %r", name, exc)
        if session.closing:
            return

        self._start_telegram_outbound_pacer(session)
        log.info("Telegram ↔ LiveKit audio bridge is active for call %s", session.call_id)
        asyncio.create_task(self._rx_watchdog(session))

    async def _rx_watchdog(self, session: CallSession) -> None:
        """Explain loudly if no caller audio arrives after CONNECTED."""
        for waited in (5, 10):
            await asyncio.sleep(5)
            if session.closing or session.frames_in:
                return
            log.warning(
                "No caller audio %ds after CONNECTED: on_frames callbacks=%s, remote=%s, "
                "signaling in=%d out=%d. Is the caller's microphone on/unmuted?",
                waited, session.cb_counts or "NONE", session.remote_state,
                session.signaling_in, session.signaling_out,
            )

    # ------------------------------------------------------------------ signaling

    async def _on_signaling_data(self, update) -> None:
        session = self._sessions_by_call.get(update.phone_call_id)
        if not session or session.closing:
            return
        payload = bytes(update.data)
        session.signaling_in += 1
        log.info("Signaling Telegram → NTgCalls: %d bytes (ready=%s)", len(payload), session.signaling_ready)
        if not session.signaling_ready:
            session.pending_signaling.append(payload)
            return
        await self._relay_signaling(session, payload)

    async def _relay_signaling(self, session: CallSession, payload: bytes) -> None:
        try:
            await self._ntg_call(self._ntg.send_signaling_data, session.ntg_id, payload, timeout=5.0)
        except Exception:
            log.exception("Could not relay Telegram signaling data to NTgCalls")

    async def _send_signaling(self, session: CallSession, payload: bytes) -> None:
        if session.closing:
            return
        session.signaling_out += 1
        log.info("Signaling NTgCalls → Telegram: %d bytes", len(payload))
        try:
            await self.client(SendSignalingDataRequest(
                peer=types.InputPhoneCall(session.call_id, session.access_hash),
                data=payload,
            ))
        except Exception:
            log.exception("Could not send NTgCalls signaling data to Telegram")

    def _build_rtc_servers(self, call) -> list:
        servers = []
        for conn in (getattr(call, "connections", None) or []):
            try:
                ipv4 = getattr(conn, "ip", None) or getattr(conn, "ipv4", None) or ""
                ipv6 = getattr(conn, "ipv6", None) or ""
                peer_tag = getattr(conn, "peer_tag", None)
                srv = self.ntgcalls.RTCServer(
                    id=conn.id,
                    ipv4=ipv4,
                    ipv6=ipv6,
                    port=conn.port,
                    username=getattr(conn, "username", None),
                    password=getattr(conn, "password", None),
                    turn=bool(getattr(conn, "turn", False)),
                    stun=bool(getattr(conn, "stun", False)),
                    tcp=bool(getattr(conn, "tcp", False)),
                    peer_tag=bytes(peer_tag) if peer_tag else None,
                )
                servers.append(srv)
                log.info(
                    "  rtc server %s ipv4=%s ipv6=%s port=%s turn=%s stun=%s tcp=%s user=%s peer_tag=%s (%s)",
                    srv.id, srv.ipv4, srv.ipv6 or "-", srv.port, srv.turn, srv.stun, srv.tcp,
                    bool(srv.username), bool(srv.peer_tag), type(conn).__name__,
                )
            except Exception:
                log.exception("Skipping invalid Telegram WebRTC endpoint")
        return servers

    # ------------------------------------------------------------------ LiveKit

    async def _join_livekit_guarded(self, session: CallSession) -> None:
        try:
            await self._join_livekit(session)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("Could not join LiveKit for call %s", session.call_id)
            await self._hangup(session, types.PhoneCallDiscardReasonHangup())

    async def _join_livekit(self, session: CallSession) -> None:
        room = self.rtc.Room()
        session.livekit_room = room
        session.livekit_audio_source = self.rtc.AudioSource(
            sample_rate=SAMPLE_RATE,
            num_channels=CHANNELS,
            queue_size_ms=100,
        )
        local_track = self.rtc.LocalAudioTrack.create_audio_track(
            "telegram-caller-audio", session.livekit_audio_source
        )

        @room.on("track_subscribed")
        def on_track_subscribed(track, publication, participant):
            if session.closing:
                return
            if track.kind == self.rtc.TrackKind.KIND_AUDIO:
                task = asyncio.create_task(self._forward_livekit_audio(session, track))
            elif track.kind == self.rtc.TrackKind.KIND_VIDEO and not session.avatar_started:
                session.avatar_started = True   # only the first video track is bridged
                log.info("LiveKit video track from %s will be shown to the Telegram caller",
                         getattr(participant, "identity", "?"))
                task = asyncio.create_task(self._forward_livekit_video(session, track))
            else:
                return
            session.outbound_tasks.add(task)
            task.add_done_callback(session.outbound_tasks.discard)

        token = (
            self.api.AccessToken(self.livekit_key, self.livekit_secret)
            .with_identity(f"telegram-{session.telegram_user_id}")
            .with_grants(self.api.VideoGrants(
                room_join=True,
                room=session.room_name,
                can_publish=True,
                can_subscribe=True,
            ))
            .to_jwt()
        )

        # Explicit dispatch is needed because Robin's worker uses agent_name="robin".
        lkapi = self.api.LiveKitAPI(self.livekit_url, self.livekit_key, self.livekit_secret)
        try:
            await lkapi.agent_dispatch.create_dispatch(
                self.api.CreateAgentDispatchRequest(
                    agent_name=self.agent_name,
                    room=session.room_name,
                    metadata=json.dumps({
                        "source": "telegram",
                        "telegram_user_id": session.telegram_user_id,
                        "telegram_call_id": session.call_id,
                    }),
                )
            )
        finally:
            await lkapi.aclose()

        await room.connect(
            self.livekit_url,
            token,
            options=self.rtc.RoomOptions(auto_subscribe=True),
        )
        await room.local_participant.publish_track(
            local_track,
            self.rtc.TrackPublishOptions(source=self.rtc.TrackSource.SOURCE_MICROPHONE),
        )
        session.inbound_task = asyncio.create_task(self._forward_telegram_audio(session))
        session.livekit_ready.set()
        log.info(
            "Telegram caller connected to LiveKit room %s; dispatched %s",
            session.room_name, self.agent_name,
        )

    async def _forward_telegram_audio(self, session: CallSession) -> None:
        """Telegram caller PCM → LiveKit published audio track."""
        assert session.inbound_audio_queue is not None
        assert session.livekit_audio_source is not None
        try:
            while not session.closing:
                raw = await session.inbound_audio_queue.get()
                try:
                    await session.livekit_audio_source.capture_frame(_pcm_frame(raw))
                except asyncio.CancelledError:
                    raise
                except Exception:
                    log.exception("Dropping an inbound audio frame")
        except asyncio.CancelledError:
            pass

    async def _forward_livekit_audio(self, session: CallSession, track) -> None:
        """Robin's LiveKit audio track → Telegram outbound queue (10 ms chunks)."""
        stream = self.rtc.AudioStream(track, sample_rate=SAMPLE_RATE, num_channels=CHANNELS)
        buf = bytearray()
        try:
            async for event in stream:
                buf += bytes(event.frame.data)
                while len(buf) >= FRAME_BYTES:
                    # deque(maxlen=...) silently discards the oldest frame when full
                    session.outbound_queue.append(bytes(buf[:FRAME_BYTES]))
                    del buf[:FRAME_BYTES]
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("LiveKit audio subscription ended for room %s", session.room_name)
        finally:
            await stream.aclose()

    async def _forward_livekit_video(self, session: CallSession, track) -> None:
        """LiveKit video track (avatar) → Telegram as Robin's camera."""
        stream = self.rtc.VideoStream(track, format=self.rtc.VideoBufferType.I420)
        min_gap = 1.0 / VIDEO_FPS
        last_sent = 0.0
        try:
            async for event in stream:
                if session.closing:
                    break
                if not session.connected:
                    continue                      # transport not up yet: drop
                now = time.monotonic()
                if now - last_sent < min_gap * 0.9:
                    continue                      # cap the frame rate
                frame = event.frame
                w, h = int(frame.width), int(frame.height)
                if w <= 0 or h <= 0 or w % 2 or h % 2:
                    if session.video_out_errors == 0:
                        log.warning("Avatar frame %dx%d has odd/invalid size; skipped", w, h)
                    session.video_out_errors += 1
                    continue
                if session.video_out_size != (w, h):
                    # First frame (or the avatar resized): (re)declare the camera.
                    try:
                        await self._ntg_call(
                            self._ntg.set_stream_sources,
                            session.ntg_id,
                            self.ntgcalls.StreamMode.CAPTURE,
                            self._media(send_video=(w, h)),
                            timeout=5.0,
                        )
                    except Exception:
                        log.exception("Could not start sending Robin's camera to Telegram")
                        return
                    session.video_out_size = (w, h)
                    log.info("Sending Robin's camera (avatar) to Telegram: %dx%d", w, h)
                rot = getattr(self.ntgcalls.VideoRotation,
                              f"VIDEO_ROTATION_{ {0: 0, 1: 90, 2: 180, 3: 270}.get(int(event.rotation), 0) }",
                              self.ntgcalls.VideoRotation.VIDEO_ROTATION_0)
                try:
                    fut = self._ntg.send_external_frame(
                        session.ntg_id,
                        self.ntgcalls.StreamDevice.CAMERA,
                        bytes(frame.data),
                        self.ntgcalls.FrameData(int(time.time() * 1000), rot, w, h),
                    )
                except Exception as exc:
                    self._note_video_send_error(session, exc)
                    continue
                last_sent = now
                session.video_out_frames += 1
                if hasattr(fut, "add_done_callback"):
                    fut.add_done_callback(functools.partial(self._on_video_send_done, session))
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("LiveKit video subscription ended for room %s", session.room_name)
        finally:
            await stream.aclose()

    def _on_video_send_done(self, session: CallSession, fut) -> None:
        if not fut.cancelled() and fut.exception() is not None:
            self._note_video_send_error(session, fut.exception())

    @staticmethod
    def _note_video_send_error(session: CallSession, exc: BaseException) -> None:
        if session.closing:
            return
        session.video_out_errors += 1
        if session.video_out_errors in (1, 100):
            log.error("send_external_frame(CAMERA) failed (%d so far): %r", session.video_out_errors, exc)

    # ------------------------------------------------------------------ outbound pacer

    def _start_telegram_outbound_pacer(self, session: CallSession) -> None:
        """Send Robin PCM to Telegram at a steady 10 ms cadence (silence if idle).

        Runs as an asyncio task: NTgCalls 3.x must be called from the loop thread.
        """
        if session.pacer_task is not None:
            return

        async def run():
            silence = bytes(FRAME_BYTES)
            step = FRAME_MS / 1000
            next_tick = time.perf_counter()
            ticks = 0
            try:
                while not session.closing and session.send_errors < MAX_SEND_ERRORS:
                    next_tick += step
                    delay = next_tick - time.perf_counter()
                    if delay > 0:
                        await asyncio.sleep(delay)
                    elif delay < -0.1:
                        next_tick = time.perf_counter()  # fell far behind: resync
                    try:
                        raw = session.outbound_queue.popleft()
                    except IndexError:
                        raw = silence
                    self._send_frame(session, raw)
                    ticks += 1
                    if ticks % STATS_EVERY_TICKS == 0:
                        log.info(
                            "call %s stats: caller→robin frames=%d, robin→caller frames=%d, "
                            "queued=%d, signaling in=%d out=%d, video in=%d (dropped %d) out=%d, on_frames cb=%s",
                            session.call_id, session.frames_in, session.frames_out,
                            len(session.outbound_queue), session.signaling_in, session.signaling_out,
                            session.video_frames, session.video_dropped, session.video_out_frames,
                            session.cb_counts or "NONE",
                        )
            except asyncio.CancelledError:
                pass
            if session.send_errors >= MAX_SEND_ERRORS and not session.closing:
                log.error("Giving up on outbound audio for call %s after repeated errors", session.call_id)

        session.pacer_task = asyncio.create_task(run())

    def _send_frame(self, session: CallSession, raw: bytes) -> None:
        try:
            fut = self._ntg.send_external_frame(
                session.ntg_id,
                self.ntgcalls.StreamDevice.MICROPHONE,
                raw,
                self.ntgcalls.FrameData(),
            )
        except Exception as exc:
            self._note_send_error(session, exc)
            return
        session.frames_out += 1
        # The result is a Future: always consume it, otherwise asyncio logs
        # "Future exception was never retrieved" for every failed frame.
        if hasattr(fut, "add_done_callback"):
            fut.add_done_callback(functools.partial(self._on_send_done, session))

    def _on_send_done(self, session: CallSession, fut) -> None:
        if fut.cancelled():
            return
        exc = fut.exception()
        if exc is not None:
            self._note_send_error(session, exc)
        else:
            session.send_errors = 0

    @staticmethod
    def _note_send_error(session: CallSession, exc: BaseException) -> None:
        if session.closing:
            return
        session.send_errors += 1
        if session.send_errors in (1, MAX_SEND_ERRORS):
            log.error("send_external_frame failed (%d in a row): %r", session.send_errors, exc)

    # ------------------------------------------------------------------ teardown

    async def _discard_call(self, call_id: int, access_hash: int, reason) -> None:
        try:
            await self.client(DiscardCallRequest(
                peer=types.InputPhoneCall(call_id, access_hash),
                duration=0,
                reason=reason,
                connection_id=0,
            ))
        except Exception:
            log.debug("Could not discard Telegram call %s (already ended?)", call_id, exc_info=True)

    async def _hangup(self, session: CallSession, reason) -> None:
        """Tell Telegram the call is over, then release everything."""
        if session.closing:
            return
        await self._discard_call(session.call_id, session.access_hash, reason)
        await self._cleanup_session(session)

    async def _cleanup_session(self, session: CallSession) -> None:
        if session.closing:
            return
        session.closing = True

        me = asyncio.current_task()
        tasks = [
            t for t in (
                session.pacer_task,
                session.inbound_task,
                session.livekit_task,
                *session.outbound_tasks,
            )
            if t is not None and t is not me and not t.done()
        ]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        try:
            await self._ntg_call(self._ntg.stop, session.ntg_id, timeout=3.0)
        except Exception:
            pass
        if session.livekit_room:
            try:
                await session.livekit_room.disconnect()
            except Exception:
                log.exception("Error disconnecting LiveKit room")

        self._sessions_by_call.pop(session.call_id, None)
        self._sessions_by_user.pop(session.telegram_user_id, None)
        self._sessions_by_ntg.pop(session.ntg_id, None)
        log.info("Call %s cleaned up", session.call_id)