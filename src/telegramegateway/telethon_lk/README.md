# Telegram user account → LiveKit / Robin

This project logs in with a **real Telegram user account** using Telethon. It
keeps normal Telegram message handling and adds an incoming **voice-call** bridge:

```text
Telegram caller
  ↕ Telegram MTProto signaling (Telethon)
  ↕ Telegram P2P WebRTC/SRTP media (NTgCalls)
  ↕ 48 kHz mono PCM bridge
  ↕ LiveKit room (backend participant)
  ↕ Robin LiveKit agent (agent_name=robin)
```

## Important scope

- Incoming Telegram **voice calls** are automatically answered and bridged in
  both audio directions.
- Incoming Telegram **video calls are declined** by this version. The audio
  bridge does not yet publish Telegram camera frames as a LiveKit video track.
- Telegram video messages and media files remain handled by `messaging.py`;
  they are not the same thing as a live video call.
- The LiveKit agent must be deployed and registered with the name configured in
  `LIVEKIT_AGENT_NAME` (default `robin`).

## Install

Use Python 3.11 or 3.12 in a dedicated virtual environment. NTgCalls ships
native wheels; availability depends on OS / architecture.

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

Or:

```bash
uv add 'telethon>=1.36,<2' cryptg python-dotenv 'ntgcalls==2.1.0' 'livekit>=1.0' 'livekit-api>=1.0' numpy scipy
```

`cryptg` is picked up automatically by Telethon when installed. It accelerates
MTProto encryption/decryption; it is not the Telegram VoIP media engine.

## Configure

```bash
cp .env.example .env
```

Fill in Telegram credentials from https://my.telegram.org/apps and LiveKit
credentials from your LiveKit project. `LIVEKIT_AGENT_NAME` must match the
`agent_name` used by your Robin `AgentServer` / `@server.rtc_session` setup.

## Run

```bash
python telegram_client.py
```

On first run, Telethon asks for the Telegram login code and your 2FA password if
enabled. Keep the generated `.session` file private; it grants access to the
Telegram account.

## How audio is bridged

- Telegram inbound PCM is delivered by NTgCalls' `on_frames` callback and
  published to LiveKit as a 48 kHz mono audio track.
- Robin's subscribed LiveKit audio track is converted to 10 ms PCM frames and
  paced into NTgCalls with `send_external_frame`.
- Each call gets a unique room name (`telegram-<call_id>`) and an explicit
  dispatch to the configured Robin agent.

## Notes / limitations

1. This is a real-time media bridge, not a SIP trunk. It bridges Telegram's
   end-to-end encrypted P2P call media to a LiveKit room after the Telegram
   account accepts the call. Make sure callers are informed that audio is being
   relayed to your LiveKit/Robin infrastructure.
2. Test with a secondary Telegram account first. Automatic answering can be
   disruptive; use a dedicated Telegram account rather than your personal one.
3. LiveKit's agent dispatch requires a named agent worker. The agent's
   `agent_name` must equal `LIVEKIT_AGENT_NAME`.
4. The NTgCalls private-call API is low-level and native. Test on your target
   Python version and Linux distribution. If native resources prove unstable,
   isolate the NTgCalls transport in a worker process.
5. Live video calls are intentionally not auto-answered yet. A separate
   NTgCalls video capture/decode path and LiveKit `VideoSource` publisher are
   needed before enabling them safely.
# telegram-connection
