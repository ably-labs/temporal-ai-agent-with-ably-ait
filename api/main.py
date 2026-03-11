import asyncio
import json
import os
import uuid
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from temporalio.api.enums.v1 import WorkflowExecutionStatus
from temporalio.client import Client
from temporalio.exceptions import TemporalError

from activities.ably_publisher import publish_complete_message
from goals import goal_list
from models.data_types import AgentGoalWorkflowParams, CombinedInput
from shared.config import TEMPORAL_TASK_QUEUE, get_temporal_client
from workflows.agent_goal_workflow import AgentGoalWorkflow

app = FastAPI()
temporal_client: Optional[Client] = None

# Current active workflow/session ID. Generated fresh for each session so
# multiple browser sessions (or sequential restarts) get unique Temporal
# workflow IDs and unique Ably channel names.
_current_workflow_id: Optional[str] = None


def _get_workflow_id() -> str:
    """Return the current session workflow ID, creating one if needed."""
    global _current_workflow_id
    if _current_workflow_id is None:
        _current_workflow_id = f"agent-workflow-{uuid.uuid4()}"
    return _current_workflow_id


def _new_workflow_id() -> str:
    """Generate a fresh session workflow ID."""
    global _current_workflow_id
    _current_workflow_id = f"agent-workflow-{uuid.uuid4()}"
    return _current_workflow_id

# Load environment variables
load_dotenv()


def get_initial_agent_goal():
    """Get the agent goal from environment variables."""
    env_goal = os.getenv(
        "AGENT_GOAL", "goal_event_flight_invoice"
    )  # if no goal is set in the env file, default to single agent mode
    for listed_goal in goal_list:
        if listed_goal.id == env_goal:
            return listed_goal


@app.on_event("startup")
async def startup_event():
    global temporal_client
    temporal_client = await get_temporal_client()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"message": "Temporal AI Agent!"}


@app.get("/ably-token")
async def get_ably_token():
    """Issue a short-lived Ably token for frontend clients (subscribe-only)."""
    api_key = os.getenv("ABLY_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="ABLY_API_KEY not configured")
    from ably import AblyRest

    client = AblyRest(api_key)
    # DEMO SHORTCUT: Production would scope capabilities to the specific session channel: ai:support:{session_id}
    token_request = await client.auth.create_token_request(
        {"capability": {"ai:*": ["subscribe", "history", "presence"]}}
    )
    return token_request.to_dict()


@app.get("/tool-data")
async def get_tool_data():
    """Calls the workflow's 'get_tool_data' query."""
    try:
        # Get workflow handle
        handle = temporal_client.get_workflow_handle(_get_workflow_id())

        # Check if the workflow is completed
        workflow_status = await handle.describe()
        if workflow_status.status == 2:
            # Workflow is completed; return an empty response
            return {}

        # Query the workflow
        tool_data = await handle.query("get_latest_tool_data")
        return tool_data
    except TemporalError as e:
        # Workflow not found; return an empty response
        print(e)
        return {}


@app.get("/get-conversation-history")
async def get_conversation_history():
    """Calls the workflow's 'get_conversation_history' query."""
    try:
        handle = temporal_client.get_workflow_handle(_get_workflow_id())

        failed_states = [
            WorkflowExecutionStatus.WORKFLOW_EXECUTION_STATUS_TERMINATED,
            WorkflowExecutionStatus.WORKFLOW_EXECUTION_STATUS_CANCELED,
            WorkflowExecutionStatus.WORKFLOW_EXECUTION_STATUS_FAILED,
        ]

        description = await handle.describe()
        if description.status in failed_states:
            print("Workflow is in a failed state. Returning empty history.")
            return {"messages": [], "workflowId": _get_workflow_id()}

        # Set a timeout for the query
        try:
            conversation_history = await asyncio.wait_for(
                handle.query("get_conversation_history"),
                timeout=5,  # Timeout after 5 seconds
            )
            # The workflow query returns {"messages": [...]}, unwrap to a flat array
            messages = conversation_history.get("messages", []) if isinstance(conversation_history, dict) else conversation_history
            return {"messages": messages, "workflowId": _get_workflow_id()}
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=404,
                detail="Temporal query timed out (worker may be unavailable).",
            )

    except TemporalError as e:
        error_message = str(e)
        print(f"Temporal error: {error_message}")

        # If worker is down or no poller is available, return a 404
        if "no poller seen for task queue recently" in error_message:
            raise HTTPException(
                status_code=404, detail="Workflow worker unavailable or not found."
            )

        if "workflow not found" in error_message or "failed state" in error_message.lower():
            result = await start_workflow()
            return {"messages": [], "workflowId": result.get("workflowId", _get_workflow_id())}
        else:
            # For other Temporal errors, return a 500
            raise HTTPException(
                status_code=500, detail="Internal server error while querying workflow."
            )


@app.get("/agent-goal")
async def get_agent_goal():
    """Calls the workflow's 'get_agent_goal' query."""
    try:
        # Get workflow handle
        handle = temporal_client.get_workflow_handle(_get_workflow_id())

        # Check if the workflow is completed
        workflow_status = await handle.describe()
        if workflow_status.status == 2:
            # Workflow is completed; return an empty response
            return {}

        # Query the workflow
        agent_goal = await handle.query("get_agent_goal")
        return agent_goal
    except TemporalError as e:
        # Workflow not found; return an empty response
        print(e)
        return {}


@app.post("/send-prompt")
async def send_prompt(prompt: str, messageId: str = None):
    workflow_id = _get_workflow_id()
    channel_name = f"ai:{workflow_id}"

    # Publish user message to Ably so ALL subscribers see it (durable session).
    # The messageId is generated by the frontend and used as the Ably message id
    # for idempotent publish + optimistic UI dedup (match by id, not content).
    await publish_complete_message(
        channel_name,
        json.dumps({"actor": "user", "response": prompt}),
        message_id=messageId,
    )

    # Create combined input with goal from environment
    combined_input = CombinedInput(
        tool_params=AgentGoalWorkflowParams(None, None),
        agent_goal=get_initial_agent_goal(),
    )

    # Signal the Temporal workflow to process the prompt
    await temporal_client.start_workflow(
        AgentGoalWorkflow.run,
        combined_input,
        id=workflow_id,
        task_queue=TEMPORAL_TASK_QUEUE,
        start_signal="user_prompt",
        start_signal_args=[prompt],
    )

    return {"message": f"Prompt '{prompt}' sent to workflow {workflow_id}.", "workflowId": workflow_id}


@app.post("/confirm")
async def send_confirm():
    """Sends a 'confirm' signal to the workflow and publishes to Ably."""
    workflow_id = _get_workflow_id()
    channel_name = f"ai:{workflow_id}"

    # Publish confirmation to Ably so all subscribers see it
    await publish_complete_message(
        channel_name,
        json.dumps({"actor": "user", "response": "Confirmed", "type": "confirm"}),
    )

    handle = temporal_client.get_workflow_handle(workflow_id)
    await handle.signal("confirm")
    return {"message": "Confirm signal sent."}


@app.post("/end-chat")
async def end_chat():
    """Sends a 'end_chat' signal to the workflow."""
    workflow_id = _get_workflow_id()

    try:
        handle = temporal_client.get_workflow_handle(workflow_id)
        await handle.signal("end_chat")
        return {"message": "End chat signal sent."}
    except TemporalError as e:
        print(e)
        # Workflow not found; return an empty response
        return {}


@app.post("/start-workflow")
async def start_workflow():
    initial_agent_goal = get_initial_agent_goal()

    combined_input = CombinedInput(
        tool_params=AgentGoalWorkflowParams(None, None),
        agent_goal=initial_agent_goal,
    )

    old_workflow_id = _get_workflow_id()
    old_channel_name = f"ai:{old_workflow_id}"

    # Notify all Ably subscribers on the OLD channel to clear their state.
    # This keeps every tab/device in sync when a new chat starts.
    await publish_complete_message(
        old_channel_name,
        json.dumps({"type": "session_reset"}),
    )

    # Try to signal the running workflow to reset via ContinueAsNew
    # (Temporal best practice — atomic, preserves execution chain).
    # If no workflow exists, start a fresh one.
    try:
        handle = temporal_client.get_workflow_handle(old_workflow_id)
        await handle.signal("reset_conversation")
    except TemporalError:
        pass  # No running workflow — start fresh below

    # Generate a new session-scoped workflow ID so concurrent sessions
    # don't collide on the same Temporal workflow or Ably channel.
    workflow_id = _new_workflow_id()

    # Start workflow (or re-start after ContinueAsNew completes).
    # start_workflow with the same ID is idempotent if already running.
    await temporal_client.start_workflow(
        AgentGoalWorkflow.run,
        combined_input,
        id=workflow_id,
        task_queue=TEMPORAL_TASK_QUEUE,
        start_signal="user_prompt",
        start_signal_args=["### " + initial_agent_goal.starter_prompt],
    )

    return {
        "message": f"Workflow started with goal's starter prompt: {initial_agent_goal.starter_prompt}.",
        "workflowId": workflow_id,
    }
