import React, { useEffect, useState, useRef, useCallback } from "react";
import NavBar from "../components/NavBar";
import ChatWindow from "../components/ChatWindow";
import { apiService } from "../services/api";
import { useAblySession } from "../services/ably";

const INITIAL_ERROR_STATE = { visible: false, message: '' };

export default function App() {
    const containerRef = useRef(null);
    const inputRef = useRef(null);
    const scrollTimeoutRef = useRef(null);

    const [workflowId, setWorkflowId] = useState(null);
    const [conversation, setConversation] = useState([]);
    const [lastMessage, setLastMessage] = useState(null);
    const [userInput, setUserInput] = useState("");
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState(INITIAL_ERROR_STATE);
    const [done, setDone] = useState(false);
    const [bootstrapped, setBootstrapped] = useState(false);

    const errorTimerRef = useRef(null);

    const handleError = useCallback((error, context) => {
        console.error(`${context}:`, error);

        const errorMessage = `Error ${context.toLowerCase()}. Please try again.`;

        setError(prevError => {
            if (prevError.visible && prevError.message === errorMessage) {
                return prevError;
            }
            return { visible: true, message: errorMessage };
        });

        if (errorTimerRef.current) {
            clearTimeout(errorTimerRef.current);
        }

        errorTimerRef.current = setTimeout(() => setError(INITIAL_ERROR_STATE), 3000);
    }, []);

    const clearErrorOnSuccess = useCallback(() => {
        if (errorTimerRef.current) {
            clearTimeout(errorTimerRef.current);
        }
        setError(INITIAL_ERROR_STATE);
    }, []);

    // Ably is the durable session layer. ALL session messages (user + agent)
    // flow through the Ably channel. This callback handles every message type.
    const handleSessionMessage = useCallback((message) => {
        const { actor, type } = message;

        if (type === 'session_reset') {
            // Another tab (or this one) started a new chat.
            // Clear all local state so every subscriber is in sync.
            setConversation([]);
            setLastMessage(null);
            setLoading(true);
            setDone(false);
            return;
        }

        if (actor === 'user') {
            // User message echoed back from the server via Ably.
            // Match against our optimistic entry by _messageId to dedup.
            const echoId = message._ablyMessageId;
            setConversation(prev => {
                const optimisticIdx = prev.findIndex(
                    m => m.actor === 'user' && m._messageId && m._messageId === echoId
                );
                if (optimisticIdx >= 0) {
                    // Promote optimistic → confirmed (remove temp flag)
                    const updated = [...prev];
                    updated[optimisticIdx] = { actor: 'user', response: message.response };
                    return updated;
                }
                // No optimistic match — this is from another tab/device or rewind
                return [...prev, { actor: 'user', response: message.response }];
            });
            clearErrorOnSuccess();
            return;
        }

        if (actor === 'agent' || !actor) {
            // Agent response (completed stream or non-streaming)
            setConversation(prev => [...prev, { actor: 'agent', response: message }]);
            setLastMessage({ actor: 'agent', response: message });
            setLoading(false);
            setDone(message.next === 'done');
            clearErrorOnSuccess();
            return;
        }

        // Confirmations and other session events — currently not rendered
        // in conversation but could be in the future.
    }, [clearErrorOnSuccess]);

    const { streamingText, isStreaming, agentPresent } = useAblySession(handleSessionMessage, workflowId);

    // The agent's working state should be visible to ALL tabs, not just the
    // one that sent the message. Three signals contribute:
    //   - loading: local optimistic state (instant in the sending tab)
    //   - agentPresent: Ably Presence (all tabs, covers the pre-stream gap)
    //   - isStreaming: Ably message stream in progress (all tabs)
    const agentWorking = loading || agentPresent || isStreaming;

    // Bootstrap: fetch conversation history from Temporal on mount.
    // This covers messages that have aged out of Ably's channel history.
    // Once subscribed, Ably drives all session state updates in real time.
    useEffect(() => {
        const bootstrap = async () => {
            try {
                const data = await apiService.getConversationHistory();
                if (data?.workflowId) setWorkflowId(data.workflowId);
                const messages = data.messages || [];

                setConversation(messages);

                if (messages.length > 0) {
                    const lastMsg = messages[messages.length - 1];
                    const isAgentMessage = lastMsg.actor === "agent";
                    setLoading(!isAgentMessage);
                    setDone(lastMsg.response?.next === "done");
                    setLastMessage(lastMsg);
                } else {
                    setLoading(false);
                    setDone(false);
                    setLastMessage(null);
                }

                clearErrorOnSuccess();
            } catch (err) {
                handleError(err, "fetching conversation");
            } finally {
                setBootstrapped(true);
            }
        };
        bootstrap();
    }, [handleError, clearErrorOnSuccess]);


    const isNearBottomRef = useRef(true);

    const checkIfNearBottom = useCallback(() => {
        const el = containerRef.current;
        if (!el) return;
        const threshold = 80; // px from bottom
        isNearBottomRef.current =
            el.scrollHeight - el.scrollTop - el.clientHeight < threshold;
    }, []);

    const scrollToBottom = useCallback(() => {
        if (!isNearBottomRef.current) return;
        const el = containerRef.current;
        if (!el) return;
        if (scrollTimeoutRef.current) {
            clearTimeout(scrollTimeoutRef.current);
        }
        scrollTimeoutRef.current = setTimeout(() => {
            el.scrollTop = el.scrollHeight;
            scrollTimeoutRef.current = null;
        }, 50);
    }, []);

    const handleContentChange = useCallback(() => {
        scrollToBottom();
    }, [scrollToBottom]);

    useEffect(() => {
        if (lastMessage || streamingText || conversation.length) {
            scrollToBottom();
        }
    }, [lastMessage, streamingText, conversation.length, scrollToBottom]);

    useEffect(() => {
        if (inputRef.current && !loading && !done) {
            inputRef.current.focus();
        }

        return () => {
            if (scrollTimeoutRef.current) {
                clearTimeout(scrollTimeoutRef.current);
            }
        };
    }, [loading, done]);

    const handleSendMessage = async () => {
        const trimmedInput = userInput.trim();
        if (!trimmedInput) return;

        // Generate a unique ID for optimistic dedup. The backend will use
        // this as the Ably message id, so the echo can be matched by id
        // instead of by content (robust even for duplicate messages).
        const messageId = crypto.randomUUID();

        try {
            setLoading(true);
            setError(INITIAL_ERROR_STATE);
            // Show optimistic message immediately with the messageId for dedup
            setConversation(prev => [...prev, {
                actor: 'user',
                response: trimmedInput,
                _messageId: messageId,
            }]);
            setUserInput("");
            isNearBottomRef.current = true;
            scrollToBottom();
            const result = await apiService.sendMessage(trimmedInput, messageId);
            // Capture workflowId from the first send (or if it changed)
            if (result?.workflowId) setWorkflowId(result.workflowId);
            // loading stays true — cleared when agent response arrives via Ably
        } catch (err) {
            // Remove optimistic user message on failure
            setConversation(prev => prev.filter(m => m._messageId !== messageId));
            handleError(err, "sending message");
            setLoading(false);
        }
    };

    const handleConfirm = async () => {
        try {
            setLoading(true);
            setError(INITIAL_ERROR_STATE);
            await apiService.confirm();
        } catch (err) {
            handleError(err, "confirming action");
            setLoading(false);
        }
    };

    const handleStartNewChat = async () => {
        try {
            setError(INITIAL_ERROR_STATE);
            // State clearing happens via the session_reset message from Ably,
            // which keeps all tabs in sync. We just kick off the API call.
            const result = await apiService.startWorkflow();
            if (result?.workflowId) setWorkflowId(result.workflowId);
            // loading stays true — cleared when welcome message arrives via Ably
        } catch (err) {
            handleError(err, "starting new chat");
            setLoading(false);
        }
    };

    return (
        <div className="flex flex-col h-screen">
            <NavBar title="Temporal AI Agent 🤖" />

            {error.visible && (
                <div className="fixed top-16 left-1/2 transform -translate-x-1/2
                    bg-red-500 text-white px-4 py-2 rounded shadow-lg z-50
                    transition-opacity duration-300">
                    {error.message}
                </div>
            )}

            <div className="flex-grow flex justify-center px-4 py-2 overflow-hidden">
                <div className="w-full max-w-lg bg-white dark:bg-gray-900 p-8 px-3 rounded shadow-md
                    flex flex-col overflow-hidden">
                    <div ref={containerRef}
                        onScroll={checkIfNearBottom}
                        className="flex-grow overflow-y-auto pb-20 pt-10 scroll-smooth">
                        <ChatWindow
                            conversation={conversation}
                            loading={agentWorking}
                            onConfirm={handleConfirm}
                            onContentChange={handleContentChange}
                            streamingText={streamingText}
                            isStreaming={isStreaming}
                        />
                        {bootstrapped && done && (
                            <div className="text-center text-sm text-gray-500 dark:text-gray-400 mt-4
                                animate-fade-in">
                                Chat ended
                            </div>
                        )}
                    </div>
                </div>
            </div>

            <div className="fixed bottom-0 left-1/2 transform -translate-x-1/2
                w-full max-w-lg bg-white dark:bg-gray-900 p-4
                border-t border-gray-300 dark:border-gray-700 shadow-lg
                transition-all duration-200"
                style={{ zIndex: 10 }}>
                <form onSubmit={(e) => {
                    e.preventDefault();
                    handleSendMessage();
                }} className="flex items-center">
                    <input
                        ref={inputRef}
                        type="text"
                        className={`flex-grow rounded-l px-3 py-2 border border-gray-300
                            dark:bg-gray-700 dark:border-gray-600 focus:outline-none
                            transition-opacity duration-200
                            ${agentWorking || done ? "opacity-50 cursor-not-allowed" : ""}`}
                        placeholder="Type your message..."
                        value={userInput}
                        onChange={(e) => setUserInput(e.target.value)}
                        disabled={agentWorking || done}
                        aria-label="Type your message"
                    />
                    <button
                        type="submit"
                        className={`bg-blue-600 hover:bg-blue-700 text-white px-4 py-2 rounded-r
                            transition-all duration-200
                            ${agentWorking || done ? "opacity-50 cursor-not-allowed" : ""}`}
                        disabled={agentWorking || done}
                        aria-label="Send message"
                    >
                        Send
                    </button>
                </form>

                <div className="text-right mt-3">
                    <button
                        onClick={handleStartNewChat}
                        className={`text-sm underline text-gray-600 dark:text-gray-400
                            hover:text-gray-800 dark:hover:text-gray-200
                            transition-all duration-200
                            ${loading ? "opacity-50 cursor-not-allowed" : ""}`}
                        disabled={loading}
                        aria-label="Start new chat"
                    >
                        Start New Chat
                    </button>
                </div>
            </div>
        </div>
    );
}
