from dataclasses import dataclass
import os
import asyncio
from typing import Any, cast
from uuid import uuid4

from agent_framework import (AgentResponseUpdate,
                             AgentRunUpdateEvent,
                             ChatClientProtocol,
                             ChatMessage,
                             Contents,
                             Executor,
                             FunctionCallContent,
                             FunctionResultContent,
                             Role, WorkflowAgent,
                             WorkflowBuilder,
                             WorkflowContext,
                             handler,
                             response_handler
                             )
from utils import setup_chat_client

@dataclass
class ReviewRequest:
    """Structured request passed from Worker to Reviewer for evaluation."""
    request_id: str
    user_messages: list[ChatMessage]
    agent_messages: list[ChatMessage]


@dataclass
class ReviewResponse:
    """Structured response from Reviewer back to Worker."""

    request_id: str
    feedback: str
    approved: bool


@dataclass
class HumanReviewRequest:
    """A request message type for escalation to a human reviewer."""

    agent_request: ReviewRequest | None = None


class Worker(Executor):
    def __init__(self, id: str, chat_client: ChatClientProtocol) -> None:
        super().__init__(id=id)
        self._chat_client = chat_client
        self._pending_requests: dict[str, tuple[ReviewRequest, list[ChatMessage]]] = {}

    @handler
    async def handle_user_messages(self, user_messages: list[ChatMessage], ctx: WorkflowContext[ReviewRequest]) -> None:
        print("Worker: Received user messages, generating response...")

        # Initial context history setup
        messages = [ChatMessage(role=Role.SYSTEM, text="You are a helpful assistant. Be concise.")]
        messages.extend(user_messages)

        print("Worker: Calling LLM to generate response...")
        response = await self._chat_client.get_response(messages=messages)
        print(f"Worker: Response generated: {response.messages[-1].text}")

        # Add agent messages to context
        messages.extend(response.messages)

        # Create review request and send to Reviewer
        request = ReviewRequest(request_id=str(uuid4()), user_messages=user_messages, agent_messages=response.messages)
        print(f"Worker: Sending response for review (ID: {request.request_id[:8]})")
        await ctx.send_message(request)
        # Track request for possible retry.
        self._pending_requests[request.request_id] = (request, messages)

    @handler
    async def handle_review_response(self, review: ReviewResponse, ctx: WorkflowContext[ReviewRequest]) -> None:
        print(f"Worker: Received review for request {review.request_id[:8]} - Approved: {review.approved}")

        if review.request_id not in self._pending_requests:
            raise ValueError(f"Unknown request ID in review: {review.request_id}")

        request, messages = self._pending_requests.pop(review.request_id)

        if review.approved:
            print("Worker: Response approved. Emitting to external consumer...")
            contents: list[Contents] = []
            for message in request.agent_messages:
                contents.extend(message.contents)

            # Emit approved result to external consumer via AgentRunUpdateEvent
            await ctx.add_event(
                AgentRunUpdateEvent(self.id, data=AgentResponseUpdate(contents=contents, role=Role.ASSISTANT))
            )
            return

        print(f"Worker: Response not approved. Feedback: {review.feedback}")
        print("Worker: Regenerating response with feedback...")

        messages.append(ChatMessage(role=Role.SYSTEM, text=review.feedback))
        messages.append(
            ChatMessage(role=Role.SYSTEM, text="Please incorporate the feedback and regenerate the response.")
        )
        messages.extend(request.user_messages)

        response = await self._chat_client.get_response(messages=messages)
        print(f"Worker: New response generated: {response.messages[-1].text}")
        messages.extend(response.messages)

        # Send updated request for re-review.
        new_request = ReviewRequest(
            request_id=review.request_id, user_messages=request.user_messages, agent_messages=response.messages
        )
        await ctx.send_message(new_request)

        self._pending_requests[new_request.request_id] = (new_request, messages)


class ReviewerWithHumanInTheLoop(Executor):
    """Executor that always escalates reviews to a human manager."""

    # when we create an instance, the id is needed so we can send responses back to it
    def __init__(self, worker_id: str, reviewer_id: str | None = None) -> None:
        # if a reviewer id is provided we use it and if not we create a custom ID
        unique_id = reviewer_id or f"{worker_id}-reviewer"
        super().__init__(id=unique_id)
        self._worker_id = worker_id

    # Handler 1 - receives the initial review request, runs when the Reviewer executor received a ReviewRequest message
    @handler
    async def review(self, request: ReviewRequest, ctx: WorkflowContext) -> None:

        print(f"Reviewer: Evaluating response for request {request.request_id[:8]}...")
        print("Reviewer: Escalating to human manager...")

        # Forward the request to a human manager by sending a HumanReviewRequest.
        await ctx.request_info(request_data=HumanReviewRequest(agent_request=request), response_type=ReviewResponse)

    # Handler 2 - receives the human response and
    @response_handler
    async def accept_human_review(
        self,
        original_request: HumanReviewRequest,
        response: ReviewResponse,
        ctx: WorkflowContext[ReviewResponse],
    ) -> None:
        # Accept the human review response and forward it back to the Worker.
        print(f"Reviewer: Accepting human review for request {response.request_id[:8]}...")
        print(f"Reviewer: Human feedback: {response.feedback}")
        print(f"Reviewer: Human approved: {response.approved}")
        print("Reviewer: Forwarding human review back to worker...")
        await ctx.send_message(response, target_id=self._worker_id)


async def simulate_human_review() -> None:
    print("Building workflow with Worker-Reviewer cycle...")

    chat_client = await setup_chat_client()  # Replace with actual chat client setup

    agent = (
        WorkflowBuilder()
        .register_executor(
            lambda: Worker(
                id="sub-worker",
                chat_client=chat_client,
            ),
            name="worker",
        )
        .register_executor(
            lambda: ReviewerWithHumanInTheLoop(worker_id="sub-worker"),
            name="reviewer",
        )
        .add_edge("worker", "reviewer")
        .add_edge("reviewer", "worker")
        .set_start_executor("worker")
        .build()
        .as_agent()
    )

    print("Running workflow agent with user query...")
    print("Query: Write a Python function to calculate factorial")
    print("-" * 50)

    # Run the agent with an initial query
    response = await agent.run("Write a Python function to calculate factorial")

    # Locate the human review function call in the response messages
    human_review_function_call: FunctionCallContent | None = None
    for message in response.messages:
        for content in message.contents:
            if isinstance(content, FunctionCallContent) and content.name == WorkflowAgent.REQUEST_INFO_FUNCTION_NAME:
                human_review_function_call = content

    # Handle the human review if required
    if human_review_function_call:
        print("\n Workflow paused - Human review required")

        # Parse the function call arguments
        human_request_args = human_review_function_call.arguments
        request = (WorkflowAgent.RequestInfoFunctionArgs.from_json(human_request_args)
                   if isinstance(human_request_args, str)
                   else WorkflowAgent.RequestInfoFunctionArgs.from_dict(cast(dict[str, Any], human_request_args)))

        human_request = request.data
        if not isinstance(human_request, HumanReviewRequest):
            raise ValueError("Expected HumanReviewRequest")
        if human_request.agent_request is None:
            raise ValueError("Human review request must include agent_request.")

        request_id = human_request.agent_request.request_id

        # Simulate human approval for demonstration purposes.
        human_response = ReviewResponse(request_id=request_id, feedback="Approved", approved=True)

        # Create the function call result object to send back to the agent.
        human_review_function_result = FunctionResultContent(
            call_id=human_review_function_call.call_id,
            result=human_response,
        )
        # Send the human review result back to the agent.
        response = await agent.run(ChatMessage(role=Role.TOOL, contents=[human_review_function_result]))
        print(f"Final Agent Response: {response.messages[-1].text}")

    print("=" * 50)
    print("Workflow completed!")


if __name__ == "__main__":
    asyncio.run(simulate_human_review())
