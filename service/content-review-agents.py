

import asyncio
from dataclasses import dataclass
from enum import Enum
from typing import Optional
from agent_framework import ChatMessage, Executor, RequestInfoEvent, Role, WorkflowBuilder, WorkflowContext, handler, response_handler

from utils import setup_chat_client


class ReviewAction(Enum):
    """Actions a supervisor can take."""
    APPROVE = "approve"
    EDIT = "edit"


class TicketPriority(Enum):
    """Ticket priority levels."""
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
    CRITICAL = "Critical"


@dataclass
class SupportTicket:
    """Represents a customer support ticket."""
    ticket_id: str
    customer_name: str
    subject: str
    description: str
    priority: TicketPriority = TicketPriority.MEDIUM


@dataclass
class DraftRequest:
    """Request from TicketIntake to DraftAgent (Worker)."""
    ticket: SupportTicket
    ticket_text: str


@dataclass
class ReviewRequest:
    """Request from DraftAgent (Worker) to Supervisor (Reviewer)."""
    ticket_id: str
    priority: str
    draft_response: str
    ticket: SupportTicket


@dataclass
class SupervisorDecision:
    """Supervisor's decision after reviewing the draft."""
    ticket_id: str
    action: ReviewAction
    modified_response: Optional[str]
    notes: str


class TicketIntakeExecutor(Executor):
    """Receives tickets and sends them to the DraftAgent."""

    def __init__(self):
        super().__init__(id="ticket-intake")

    @handler
    async def handle_ticket(self, ticket: SupportTicket, ctx: WorkflowContext[DraftRequest]
                            ) -> None:
        """Process incoming ticket and send to DraftAgent."""

        print(f"Ticket Intake: {ticket.ticket_id} - {ticket.customer_name} ({ticket.priority.value})\n")
        print()
        ticket_text = f"""
            Ticket {ticket.ticket_id} - {ticket.customer_name})
            Priority: {ticket.priority.value} | Subject: {ticket.subject}
            Customer Message:
            {ticket.description}
            Please analyze this ticket and draft an appropriate response.
        """
        await ctx.send_message(DraftRequest(ticket=ticket, ticket_text=ticket_text))


class DraftAgentExecutor(Executor):
    """Generates AI draft responses and sends for supervisor review."""

    def __init__(self, chat_client):
        super().__init__(id="draft-agent")
        self._chat_client = chat_client
        self._pending_tickets: dict[str, SupportTicket] = {}

    @handler
    async def handle_draft_request(self, request: DraftRequest, ctx: WorkflowContext[ReviewRequest]
                                   ) -> None:
        """Generate AI draft and send for review."""
        print(f"Draft Agent: Generating response for {request.ticket.ticket_id}")

        INSTRUCTIONS = """
            You are an experienced customer support specialist. Your job is to:
            1. Analyze the support ticket
            2. Draft a professional, empathetic response

            For refund requests:
            - Acknowledge the customer's frustration
            - Explain the refund policy (14-day money-back guarantee)
            - Offer alternatives if applicable (troubleshooting, downgrade)
            - Be professional but empathetic

            Keep your response to 3-4 sentences. Be concise but helpful.
        """

        response = await self._chat_client.get_response(messages=[
            ChatMessage(role=Role.SYSTEM, text=INSTRUCTIONS),
            ChatMessage(role=Role.USER, text=request.ticket_text)
        ])

        draft_response = response.messages[-1].text

        self._pending_tickets[request.ticket.ticket_id] = request.ticket
        review_request = ReviewRequest(
            ticket_id=request.ticket.ticket_id,
            priority=request.ticket.priority.value,
            draft_response=draft_response,
            ticket=request.ticket
        )
        await ctx.send_message(review_request)

    @handler
    async def handle_supervisor_decision(self, decision: SupervisorDecision, ctx: WorkflowContext
                                         ) -> None:
        """Handle supervisor's decision (approve/edit/escalate)."""

        print(f"Draft Agent: Received supervisor decision for {decision.ticket_id}")
        ticket = self._pending_tickets.pop(decision.ticket_id)

        if decision.action == ReviewAction.APPROVE:
            print(f"   ✓ Response approved - sent to {ticket.customer_name} | {decision.ticket_id} RESOLVED")
        elif decision.action == ReviewAction.EDIT:
            print(f"   ✓ Modified response - sent to {ticket.customer_name} | {decision.ticket_id} RESOLVED")


class SupervisorReviewerExecutor(Executor):
    """Escalates reviews to human supervisor."""

    def __init__(self, draft_agent_id: str):
        super().__init__(id="supervisor-reviewer")
        self._draft_agent_id = draft_agent_id

    @handler
    async def review(self, request: ReviewRequest, ctx: WorkflowContext) -> None:
        print(f"Supervisor Reviewer: Escalating {request.ticket_id} to human\n")

        await ctx.request_info(
            request_data=request,
            response_type=SupervisorDecision
        )

    @response_handler
    async def accept_supervisor_decision(
        self,
        original_request: ReviewRequest,
        response: SupervisorDecision,
        ctx: WorkflowContext[SupervisorDecision]
    ) -> None:
        print(f"Supervisor Reviewer: Forwarding decision to Draft Agent\n")
        await ctx.send_message(response, target_id=self._draft_agent_id)


def handle_supervisor_review_console(review_request: ReviewRequest) -> SupervisorDecision:
    """Console-based supervisor review."""

    print("\n" + "=" * 60)
    print(f"REVIEW: {review_request.ticket_id} | {review_request.priority}")
    print("=" * 60)
    print(review_request.draft_response)
    print("-" * 60)

    while True:
        choice = input("\n[1] Approve  [2] Edit: ").strip()

        if choice == "1":
            print("Response Approved\n")
            return SupervisorDecision(
                ticket_id=review_request.ticket_id,
                action=ReviewAction.APPROVE,
                modified_response=None,
                notes="Approved"
            )
        elif choice == "2":
            modified = input("Modified response: ").strip()
            print("Response Modified\n")
            return SupervisorDecision(
                ticket_id=review_request.ticket_id,
                action=ReviewAction.EDIT,
                modified_response=modified,
                notes="Modified by supervisor"
            )
        else:
            print("Invalid. Enter 1 or 2.")


def build_workflow(chat_client):

    workflow = (
        WorkflowBuilder()
        .register_executor(
            lambda: TicketIntakeExecutor(),
            name="intake"
        )
        .register_executor(
            lambda: DraftAgentExecutor(chat_client),
            name="draft-agent"
        )
        .register_executor(
            lambda: SupervisorReviewerExecutor(draft_agent_id="draft-agent"),
            name="supervisor"
        )
        .add_edge("intake", "draft-agent")
        .add_edge("draft-agent", "supervisor")
        .add_edge("supervisor", "draft-agent")
        .set_start_executor("intake")
        .build()
    )

    return workflow


async def simulate_ticket_processing():
    chat_client = await setup_chat_client()
    print("Human-in-the-Loop Workflow: Customer Support Ticket System")
    print("=" * 70)
    print()

    workflow = build_workflow(chat_client)
    sample_ticket = SupportTicket(
        ticket_id="TKT-78542",
        customer_name="Sarah Johnson",
        subject="Request for full refund on subscription",
        description=(
            "I signed up for the annual premium plan last week but the features don't work as advertised. "
            "The video conferencing keeps dropping and the file storage is extremely slow. "
            "I want a full refund and to cancel my subscription immediately."
        ),
        priority=TicketPriority.HIGH
    )

    print(f"Incoming: {sample_ticket.ticket_id} - {sample_ticket.customer_name}")
    print(f"Subject: {sample_ticket.subject}\n")
    print("Starting workflow...")

    events = []
    async for event in workflow.run_stream(sample_ticket):
        events.append(event)

    request_info_events = [
        event for event in events
        if isinstance(event, RequestInfoEvent)
    ]

    if request_info_events:
        print(f"  Pause - {len(request_info_events)} supervisor review(s) needed")
        responses = {}
        for event in request_info_events:
            if isinstance(event.data, ReviewRequest):
                decision = handle_supervisor_review_console(event.data)
                responses[event.request_id] = decision

        print("Resuming workflow with supervisor decision(s)...")
        async for event in workflow.send_responses_streaming(responses):
            events.append(event)

    print(" Workflow completed!")


if __name__ == "__main__":
    import sys
    if "--server" in sys.argv:
        import os
        from agent_framework.devui import serve
        chat_client = asyncio.run(setup_chat_client())
        workflow = build_workflow(chat_client)
        port = int(os.environ.get("AGENTDEV_PORT", 8088))
        serve(entities=[workflow], port=port)
    else:
        asyncio.run(simulate_ticket_processing())
