"""Ably AI Transport publisher for streaming LLM tokens from Temporal activities.

Two publishing patterns are used:

  Streaming (message-per-response):
    1. create_stream_message() — publish empty message, get serial
    2. append_token() — stream token deltas as they arrive from the LLM
    3. complete_stream() — update with extras.headers.status="complete"

  Non-streaming (single complete message):
    1. publish_complete_message() — publish with extras.headers.status="complete"

  Presence (agent thinking indicator):
    1. enter_agent_presence() — signal that the agent is processing
    2. leave_agent_presence() — signal that the agent has finished
    Presence is visible to all subscribers on the channel, so every tab/device
    sees when the agent is thinking. If the worker crashes, Ably automatically
    fires a presence leave event — no stale "thinking" indicators.

Convention: a subscriber receiving a message checks extras.headers.status.
If status="complete", the message is final — no further appends or updates
will follow. If status is absent, the message is part of an active stream
and the subscriber should expect appends followed by an update with
status="complete".

Architecture: Ably is the primary session state layer between agent and client.
Temporal is the durable agent state (workflow history, tool execution). The
completion message carries the full structured response (tool_data) so the
frontend can update its UI directly from Ably without an HTTP round-trip
back to Temporal after every agent response.

See: https://ably.com/docs/ai-transport/token-streaming/message-per-response
"""

import os
from typing import Optional

from ably import AblyRealtime
from ably.types.message import Message

_ably_client = None


async def get_ably_client() -> Optional[AblyRealtime]:
    """Lazy-initialize a shared Ably Realtime client.

    Uses a single WebSocket connection for all publishes, which guarantees
    message ordering and pipelines requests for throughput.
    """
    global _ably_client
    if _ably_client is None:
        api_key = os.environ.get("ABLY_API_KEY")
        if not api_key:
            return None
        _ably_client = AblyRealtime(api_key, client_id="temporal-agent")
        await _ably_client.connection.once_async("connected")
    return _ably_client


async def publish_complete_message(
    channel_name: str, data, message_id: str = None
) -> None:
    """Publish a non-streaming message, marked complete immediately.

    Use this for messages that don't need token-by-token streaming (e.g.
    user messages, confirmations, short status updates). The message arrives
    with extras.headers.status="complete" so subscribers know it's final
    and won't receive further appends or updates.

    If message_id is provided it's set as the Ably message id, making the
    publish idempotent — a retry with the same id is a no-op.  The frontend
    can generate this id and use it to match the optimistic local entry
    against the confirmed Ably echo (robust dedup without content matching).
    """
    client = await get_ably_client()
    if client is None:
        return
    channel = client.channels.get(channel_name)
    msg_kwargs = {
        "name": "response",
        "data": data,
        "extras": {"headers": {"status": "complete"}},
    }
    if message_id:
        msg_kwargs["id"] = message_id
    await channel.publish(Message(**msg_kwargs))


async def create_stream_message(channel_name: str) -> Optional[str]:
    """Create an empty message on the channel, returning its serial for appending.

    The message is published WITHOUT extras.headers.status, signalling to
    subscribers that this is a streaming message — appends will follow,
    and an update with status="complete" will signal the end of the stream.
    """
    client = await get_ably_client()
    if client is None:
        return None
    channel = client.channels.get(channel_name)
    result = await channel.publish(Message(name="response", data=""))
    return result.serials[0] if result.serials else None


async def append_token(channel_name: str, serial: str, delta: str):
    """Append a token delta to an existing streaming message.

    Uses the Ably Realtime WebSocket which pipelines requests — each call
    writes to the socket immediately. Order is guaranteed by the connection.
    """
    client = await get_ably_client()
    if client is None:
        return
    channel = client.channels.get(channel_name)
    await channel.append_message(Message(serial=serial, data=delta))


async def complete_stream(
    channel_name: str,
    serial: str,
    structured_response: dict = None,
):
    """Signal stream completion with the full structured response.

    The structured_response (tool_data dict) is included in the message data
    so the frontend can update session state directly from Ably — no HTTP
    fetch to Temporal needed.
    """
    client = await get_ably_client()
    if client is None:
        return
    channel = client.channels.get(channel_name)
    msg_kwargs = {
        "serial": serial,
        "extras": {"headers": {"status": "complete"}},
    }
    if structured_response is not None:
        msg_kwargs["data"] = structured_response
    await channel.update_message(Message(**msg_kwargs))


async def enter_agent_presence(channel_name: str) -> None:
    """Enter presence on the session channel to signal the agent is processing.

    All subscribers (every tab/device) see this and can show a "thinking"
    indicator. If the worker crashes, Ably automatically fires a presence
    leave event — no stale indicators.

    Best-effort: errors are logged but never propagated. Presence is a UX
    enhancement — it must not cause Temporal activity failures or retries.
    """
    try:
        client = await get_ably_client()
        if client is None:
            return
        channel = client.channels.get(channel_name)
        await channel.presence.enter({"status": "processing"})
    except Exception as e:
        print(f"[presence] enter failed (non-fatal): {e}")


async def leave_agent_presence(channel_name: str) -> None:
    """Leave presence to signal the agent has finished processing.

    Best-effort: see enter_agent_presence for rationale.
    """
    try:
        client = await get_ably_client()
        if client is None:
            return
        channel = client.channels.get(channel_name)
        await channel.presence.leave()
    except Exception as e:
        print(f"[presence] leave failed (non-fatal): {e}")
