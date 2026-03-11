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
    2. leave_agent_presence() — signal that the agent has finished, with
       handover data {"status": "handing-over"} so clients can distinguish
       a deliberate step transition from a crash (where Ably fires a bare
       leave with no data).
    Presence is visible to all subscribers on the channel, so every tab/device
    sees when the agent is thinking. If the worker crashes, Ably automatically
    fires a presence leave event — no stale "thinking" indicators.

  Per-activity clients:
    Each activity creates its own Ably client with a unique clientId
    (temporal-agent:{session_id}) and closes it when done. This is correct
    because Temporal activities have no worker affinity — sequential activities
    from the same workflow can land on different worker processes, so caching
    clients in a dict would leak connections on workers that never see the
    cleanup call.

    IMPORTANT: Within a single activity, helper functions (enter_agent_presence,
    append_token, complete_stream, etc.) share the same client. Creating a new
    client per helper call would break presence (enter/leave must be on the
    same connection) and waste ~100-300ms per WebSocket handshake — especially
    costly for append_token which is called per LLM token (50-200 times).
    All helpers accept an optional ``client`` parameter for this purpose.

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

import asyncio
import os
from typing import Optional

from ably import AblyRealtime
from ably.types.message import Message

# SIMPLIFICATION OPPORTUNITY: Each activity creates and closes its own Realtime client.
# The SDK should provide connection pooling with identity isolation — one pooled connection,
# multiple independent clientIds with their own presence and message identity.


async def create_session_ably_client(session_id: str) -> Optional[AblyRealtime]:
    """Create a new Ably Realtime client scoped to a specific session.

    Each call creates a fresh client with a unique clientId so concurrent
    workflows don't collide on presence. The caller MUST close the returned
    client when done (typically in a finally block).

    Returns None if ABLY_API_KEY is not set.
    """
    api_key = os.environ.get("ABLY_API_KEY")
    if not api_key:
        return None
    client = AblyRealtime(api_key, client_id=f"temporal-agent:{session_id}")
    await client.connection.once_async("connected")
    return client


def _session_id_from_channel(channel_name: str) -> str:
    """Extract the session/workflow id from a channel name like 'ai:{id}'."""
    return channel_name.removeprefix("ai:")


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
    client = await create_session_ably_client(_session_id_from_channel(channel_name))
    if client is None:
        return
    try:
        channel = client.channels.get(channel_name)
        msg_kwargs = {
            "name": "response",
            "data": data,
            "extras": {"headers": {"status": "complete"}},
        }
        if message_id:
            msg_kwargs["id"] = message_id
        await channel.publish(Message(**msg_kwargs))
    finally:
        await client.close()


async def create_stream_message(
    channel_name: str, client: AblyRealtime = None
) -> Optional[str]:
    """Create an empty message on the channel, returning its serial for appending.

    The message is published WITHOUT extras.headers.status, signalling to
    subscribers that this is a streaming message — appends will follow,
    and an update with status="complete" will signal the end of the stream.

    If ``client`` is provided, it is used directly and NOT closed (the caller
    owns its lifecycle). Otherwise a fresh client is created and closed.
    """
    owns_client = client is None
    if owns_client:
        client = await create_session_ably_client(
            _session_id_from_channel(channel_name)
        )
    if client is None:
        return None
    try:
        channel = client.channels.get(channel_name)
        result = await channel.publish(Message(name="response", data=""))
        return result.serials[0] if result.serials else None
    finally:
        if owns_client:
            await client.close()


async def append_token(
    channel_name: str, serial: str, delta: str, client: AblyRealtime = None
):
    """Append a token delta to an existing streaming message.

    If ``client`` is provided (recommended when called inside an activity
    that makes many sequential appends), it is reused and NOT closed.
    Otherwise a fresh client is created and closed per call.
    """
    owns_client = client is None
    if owns_client:
        client = await create_session_ably_client(
            _session_id_from_channel(channel_name)
        )
    if client is None:
        return
    try:
        channel = client.channels.get(channel_name)
        await channel.append_message(Message(serial=serial, data=delta))
    finally:
        if owns_client:
            await client.close()


async def complete_stream(
    channel_name: str,
    serial: str,
    structured_response: dict = None,
    client: AblyRealtime = None,
):
    """Signal stream completion with the full structured response.

    The structured_response (tool_data dict) is included in the message data
    so the frontend can update session state directly from Ably — no HTTP
    fetch to Temporal needed.

    If ``client`` is provided it is reused and NOT closed.
    """
    owns_client = client is None
    if owns_client:
        client = await create_session_ably_client(
            _session_id_from_channel(channel_name)
        )
    if client is None:
        return
    try:
        channel = client.channels.get(channel_name)
        msg_kwargs = {
            "serial": serial,
            "extras": {"headers": {"status": "complete"}},
        }
        if structured_response is not None:
            msg_kwargs["data"] = structured_response
        await channel.update_message(Message(**msg_kwargs))
    finally:
        if owns_client:
            await client.close()


async def enter_agent_presence(
    channel_name: str, client: AblyRealtime = None
) -> None:
    """Enter presence on the session channel to signal the agent is processing.

    All subscribers (every tab/device) see this and can show a "thinking"
    indicator. If the worker crashes, Ably automatically fires a presence
    leave event — no stale indicators.

    If ``client`` is provided it is reused and NOT closed. The caller must
    keep the client alive for the duration of presence — closing the client
    triggers an automatic presence leave on the server.

    Best-effort: errors are logged but never propagated. Presence is a UX
    enhancement — it must not cause Temporal activity failures or retries.
    """
    try:
        owns_client = client is None
        if owns_client:
            client = await create_session_ably_client(
                _session_id_from_channel(channel_name)
            )
        if client is None:
            return
        try:
            channel = client.channels.get(channel_name)
            await channel.presence.enter({"status": "processing"})
        finally:
            if owns_client:
                await client.close()
    except Exception as e:
        print(f"[presence] enter failed (non-fatal): {e}")


async def leave_agent_presence(
    channel_name: str, client: AblyRealtime = None
) -> None:
    """Leave presence with handover data to signal a deliberate step transition.

    The {"status": "handing-over"} data lets clients distinguish a normal
    leave (agent finished this step, will re-enter for the next) from a
    crash leave (Ably auto-fires leave with no data when the connection drops).

    IMPORTANT: ``client`` must be the SAME client that called enter_agent_presence.
    Presence is scoped to a connection — leaving from a different connection is a no-op.

    Best-effort: see enter_agent_presence for rationale.
    """
    try:
        owns_client = client is None
        if owns_client:
            client = await create_session_ably_client(
                _session_id_from_channel(channel_name)
            )
        if client is None:
            return
        try:
            channel = client.channels.get(channel_name)
            await channel.presence.leave({"status": "handing-over"})
        finally:
            if owns_client:
                await client.close()
    except Exception as e:
        print(f"[presence] leave failed (non-fatal): {e}")


async def close_after_handover(
    client: AblyRealtime, channel_name: str, timeout_s: float = 15.0
) -> None:
    """Close a session client safely during a presence handover.

    After an activity calls presence.leave({ status: 'handing-over' }), the
    next activity will create a new client and enter presence. If we close
    immediately, the connection drop fires a bare presence leave that arrives
    at the frontend *before* the next activity has entered — causing a brief
    "agent disconnected" flicker.

    This helper keeps the connection alive until one of:
      a) A new presence enter from a temporal-agent:* member → close immediately
      b) The timeout (default 15s) elapses → close anyway

    Fire-and-forget safe: call with asyncio.create_task() from the activity's
    finally block so the activity can return immediately.
    """
    try:
        channel = client.channels.get(channel_name)
        resolved = asyncio.Event()

        async def on_presence(msg):
            if msg.action == "enter" and (msg.client_id or "").startswith(
                "temporal-agent:"
            ):
                resolved.set()

        await channel.presence.subscribe(on_presence)

        try:
            await asyncio.wait_for(resolved.wait(), timeout=timeout_s)
        except asyncio.TimeoutError:
            pass  # Timeout — close anyway

        channel.presence.unsubscribe(on_presence)
    except Exception as e:
        print(f"[presence] close_after_handover error (non-fatal): {e}")
    finally:
        await client.close()
