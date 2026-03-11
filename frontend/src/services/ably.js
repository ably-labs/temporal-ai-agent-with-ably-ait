/**
 * Ably AI Transport client — durable session layer.
 *
 * Architecture: Ably owns the real-time session between agent and client.
 * Temporal owns the durable agent state (workflow history, tool execution).
 *
 *   Temporal (agent state) --> Ably (session state) --> Frontend
 *
 * ALL user-visible session state flows through the Ably channel:
 *   - User messages (published by the backend on behalf of the user)
 *   - Agent responses (streamed token-by-token via message actions)
 *   - Confirmations and other session events
 *
 * This makes the session durable: any subscriber (new tab, reload, different
 * device) sees the complete conversation by subscribing to the same channel.
 *
 * Agent responses use the message-per-response streaming pattern:
 *   1. Token deltas stream via message.append (live typing effect)
 *   2. On completion, message.update carries the full structured response
 *   3. Non-streaming messages arrive with status="complete" at create time
 *
 * Recovery: after attaching, the subscriber fetches channel history
 * (untilAttach) to catch any in-flight stream.
 *
 * See: https://ably.com/docs/ai-transport/token-streaming/message-per-response
 */
import * as Ably from 'ably';
import { useState, useEffect, useRef } from 'react';

let ablyClient = null;

function getAblyClient() {
    if (!ablyClient) {
        ablyClient = new Ably.Realtime({
            authCallback: async (_tokenParams, callback) => {
                try {
                    const res = await fetch('/ably-token');
                    if (!res.ok) throw new Error('Failed to get Ably token');
                    const tokenRequest = await res.json();
                    callback(null, tokenRequest);
                } catch (err) {
                    callback(err, null);
                }
            },
        });
    }
    return ablyClient;
}

/**
 * Parse structured data from an Ably message's data field.
 * Returns the parsed object, or null if unparseable.
 */
function parseMessageData(data) {
    if (!data) return null;
    try {
        return typeof data === 'string' ? JSON.parse(data) : data;
    } catch (_) {
        return null;
    }
}

/**
 * React hook: subscribes to an Ably session channel and handles all
 * session messages — both user messages and agent streaming responses.
 *
 * All user-visible state flows through this channel (durable session):
 *   - User messages: non-streaming, status="complete" at create, actor="user"
 *   - Agent responses: streaming (create/append/update), actor="agent"
 *   - Confirmations: non-streaming, status="complete", type="confirm"
 *
 * @param {Function} onSessionMessage - called for each completed session message
 *   Receives { actor, response, type?, _messageId? } where:
 *     actor="user"  → user message echoed back from the server
 *     actor="agent" → completed agent response (tool_data)
 * @param {string} workflowId - Temporal workflow ID (channel = ai:{workflowId})
 *
 * Returns { streamingText, isStreaming, agentPresent }.
 */
export function useAblySession(onSessionMessage, workflowId) {
    const [streamingText, setStreamingText] = useState('');
    const [isStreaming, setIsStreaming] = useState(false);
    const [agentPresent, setAgentPresent] = useState(false);
    const channelRef = useRef(null);
    const responsesRef = useRef(new Map());
    const activeSerialRef = useRef(null);
    const onSessionMessageRef = useRef(onSessionMessage);
    onSessionMessageRef.current = onSessionMessage;

    useEffect(() => {
        if (!workflowId) return; // Wait until we know the workflow ID
        let mounted = true;
        const channelName = `ai:${workflowId}`;

        const client = getAblyClient();
        const channel = client.channels.get(channelName);
        channelRef.current = channel;

        // Presence state helpers — defined here so both message handlers and
        // presence handlers can use them within the same effect closure.
        const handoverTimeoutRef = { current: null };
        const clearAgentPresence = () => {
            if (handoverTimeoutRef.current) {
                clearTimeout(handoverTimeoutRef.current);
                handoverTimeoutRef.current = null;
            }
            setAgentPresent(false);
        };

        // SIMPLIFICATION OPPORTUNITY: Consumers must manually check message status to detect
        // terminal states. The SDK should provide built-in terminal status detection.
        channel.subscribe((message) => {
            if (!mounted) return;
            switch (message.action) {
                case 'message.create':
                    // Convention: status="complete" at create time means this
                    // is a non-streaming message — deliver it immediately.
                    // This covers user messages, confirmations, and any other
                    // session event that doesn't need token streaming.
                    if (message.extras?.headers?.status === 'complete') {
                        const structured = parseMessageData(message.data);
                        if (structured) {
                            // Attach the Ably message id so the frontend can
                            // match this echo against its optimistic entry.
                            structured._ablyMessageId = message.id;

                            // Clear presence immediately when the agent's turn is over
                            if (structured.next === 'question' || structured.next === 'confirm' || structured.next === 'done') {
                                clearAgentPresence();
                            }

                            onSessionMessageRef.current?.(structured);
                        }
                        break;
                    }
                    // No status — start of a streaming message (agent response).
                    responsesRef.current.set(message.serial, message.data || '');
                    activeSerialRef.current = message.serial;
                    setIsStreaming(true);
                    setStreamingText(message.data || '');
                    break;

                // SIMPLIFICATION OPPORTUNITY: Every AI Transport consumer writes this same
                // accumulation logic. The SDK should provide a built-in subscribe_accumulated()
                // helper that handles fragment assembly and terminal status detection.
                case 'message.append': {
                    if (!responsesRef.current.has(message.serial)) {
                        responsesRef.current.set(message.serial, '');
                        activeSerialRef.current = message.serial;
                        setIsStreaming(true);
                    }
                    const current = responsesRef.current.get(message.serial);
                    const updated = current + (message.data || '');
                    responsesRef.current.set(message.serial, updated);
                    if (message.serial === activeSerialRef.current) {
                        setStreamingText(updated);
                    }
                    break;
                }

                case 'message.update':
                    if (message.extras?.headers?.status === 'complete') {
                        let structured = parseMessageData(message.data);

                        // Fallback: construct minimal response from streamed text
                        if (!structured) {
                            structured = {
                                response: responsesRef.current.get(message.serial) || '',
                                next: 'question',
                            };
                        }

                        activeSerialRef.current = null;
                        setIsStreaming(false);
                        setStreamingText('');

                        // The `next` field tells us whether the agent's turn is over.
                        // "question" or "confirm" = agent is waiting for user input.
                        // "tool" = more steps coming (presence handover bridges the gap).
                        // Clear presence immediately when the turn is over so the input
                        // enables without waiting for the 2s handover grace period.
                        if (structured.next === 'question' || structured.next === 'confirm' || structured.next === 'done') {
                            clearAgentPresence();
                        }

                        onSessionMessageRef.current?.(structured);
                        break;
                    }
                    // Non-completion update: replace accumulated text
                    responsesRef.current.set(message.serial, message.data || '');
                    if (message.serial === activeSerialRef.current) {
                        setStreamingText(message.data || '');
                    }
                    break;
            }
        });

        // Presence: the agent enters presence while processing a prompt.
        // All subscribers see this, so every tab shows a thinking indicator.
        //
        // Leave events carry data to distinguish deliberate transitions from crashes:
        //   - {status: "handing-over"}: agent finished a step, will re-enter shortly
        //   - no data (or missing status): worker crashed, Ably auto-fired leave
        //
        // On "handing-over" we keep agentPresent true briefly so the UI doesn't
        // flicker between steps. On a crash leave we clear it immediately.
        channel.presence.subscribe((msg) => {
            if (!mounted) return;
            if (msg.action === 'enter' || msg.action === 'update') {
                if (handoverTimeoutRef.current) {
                    clearTimeout(handoverTimeoutRef.current);
                    handoverTimeoutRef.current = null;
                }
                setAgentPresent(true);
            } else if (msg.action === 'leave') {
                const isHandover = msg.data?.status === 'handing-over';
                if (isHandover) {
                    // Brief grace period — agent will re-enter for the next step.
                    // If it doesn't re-enter within 2s, clear the indicator.
                    handoverTimeoutRef.current = setTimeout(() => {
                        if (mounted) setAgentPresent(false);
                        handoverTimeoutRef.current = null;
                    }, 2000);
                } else {
                    // Crash or final leave — clear immediately.
                    setAgentPresent(false);
                }
            }
        });

        // After attaching, check for in-flight streams via history.
        // untilAttach guarantees no gap between history and live subscription.
        //
        // History returns materialized messages (one per message serial, with
        // appends folded in). extras.headers.status is preserved, so we use
        // it to distinguish completed messages from in-flight streams.
        channel.whenState('attached').then(async () => {
            if (!mounted) return;

            // Check if the agent is already present (opened a new tab
            // while the agent is mid-processing).
            try {
                const members = await channel.presence.get();
                if (mounted) setAgentPresent(members.length > 0);
            } catch (_) {
                // Best-effort
            }

            try {
                const history = await channel.history({ untilAttach: true, limit: 1 });
                if (history.items.length === 0) return;

                const latest = history.items[0];

                // status="complete" means this message is finished — either
                // a completed stream or a non-streaming message. Nothing to resume.
                if (latest.extras?.headers?.status === 'complete') return;

                // No status = in-flight stream. Resume with accumulated text.
                const text = latest.data || '';
                responsesRef.current.set(latest.serial, text);
                activeSerialRef.current = latest.serial;
                if (text) {
                    setIsStreaming(true);
                    setStreamingText(text);
                }
            } catch (_) {
                // Best-effort recovery
            }
        });

        return () => {
            mounted = false;
            if (handoverTimeoutRef.current) {
                clearTimeout(handoverTimeoutRef.current);
            }
            channel.unsubscribe();
            channel.presence.unsubscribe();
        };
    }, [workflowId]);

    return { streamingText, isStreaming, agentPresent };
}
