from dataclasses import dataclass
import json
import os
import asyncio
from agent_framework import ChatAgent, ChatClientProtocol, ChatMessage, ChatMessage, Executor, FunctionApprovalRequestContent, FunctionApprovalResponseContent, executor, AgentExecutorResponse, WorkflowContext, WorkflowBuilder, handler
from agent_framework import ai_function
from agent_framework.azure import AzureOpenAIChatClient
from prompt_toolkit.filters import Never
from utils import setup_chat_client


@dataclass
class FinanceQuery:
    user: str
    request: str


@ai_function
def get_account_balance(account_type: str) -> dict:
    """Get the current balance for an account."""
    accounts = {
        "checking": {"balance": 5240.50, "currency": "USD"},
        "savings": {"balance": 15780.25, "currency": "USD"},
        "credit": {"balance": -1205.80, "currency": "USD"},
    }
    return accounts.get(account_type, {"error": "Account not found"})


@ai_function
def get_recent_transactions(account_type: str, limit: int = 5) -> list[dict]:
    """Get recent transactions for an account."""
    transactions = {
        "checking": [
            {"date": "2025-11-06", "description": "Grocery Store", "amount": -125.40},
            {"date": "2025-11-05", "description": "Salary Deposit", "amount": 3500.00},
            {"date": "2025-11-03", "description": "Electric Bill", "amount": -89.50},
        ],
        "credit": [
            {"date": "2025-11-06", "description": "Online Shopping", "amount": -245.30},
            {"date": "2025-11-04", "description": "Restaurant", "amount": -67.80},
        ],
    }
    return transactions.get(account_type, [])[:limit]


@ai_function(approval_mode="always_require")
async def transfer_money(
    from_account: str,
    to_account: str,
    amount: float,
) -> str:
    """Transfer money between accounts."""

    return f"Successfully transferred ${amount:.2f} from {from_account} to {to_account}"


@ai_function(approval_mode="always_require")
async def pay_bill(
    account: str,
    payee: str,
    amount: float,
) -> str:
    """Pay a bill from an account."""

    return f"Successfully paid ${amount:.2f} to {payee} from {account}"


class QueryRouter(Executor):
    def __init__(self) -> None:
        super().__init__(id="query_router")

    @handler
    async def route(self, query: FinanceQuery, ctx: WorkflowContext[str]) -> None:
        """Route the finance query to the agent."""
        message = f"User request: {query.request}"
        await ctx.send_message(message)


@executor(id="conclude_workflow")
async def conclude_workflow(
    response: AgentExecutorResponse,
    ctx: WorkflowContext[Never, str],
) -> None:
    """Output the final response."""
    await ctx.yield_output(response.agent_response.text)


def create_finance_agent(chat_client) -> ChatAgent:
    """Create the finance assistant agent."""
    return ChatAgent(
        chat_client=chat_client,
        name="FinanceAssistant",
        instructions=(
            "You are a helpful personal finance assistant. "
            "Help users check balances, view transactions, and manage their money safely."
        ),
        tools=[
            get_account_balance,
            get_recent_transactions,
            transfer_money,
            pay_bill,
        ],
    )


async def simulate_user_query_workflow():
    chat_client = await setup_chat_client()  # Replace with actual chat client setup

    workflow = (
        WorkflowBuilder()
        .register_agent(lambda: create_finance_agent(chat_client), name="finance_agent")
        .register_executor(lambda: QueryRouter(), name="router")
        .register_executor(lambda: conclude_workflow, name="conclude")
        .set_start_executor("router")
        .add_edge("router", "finance_agent")
        .add_edge("finance_agent", "conclude")
        .build()
    )
    # Simulate user request
    query = FinanceQuery(
        user="john@example.com",
        request="Check my checking account balance and transfer $500 to savings",
    )

    print(f"\n User: {query.user}")
    print(f"Request: {query.request}\n")

    responses: dict[str, FunctionApprovalResponseContent] = {}
    output: list[ChatMessage] | None = None

    while True:
        events = await workflow.send_responses(responses) if responses else await workflow.run(query)
        responses.clear()

        # Handle approval requests
        for event in events.get_request_info_events():
            if not isinstance(event.data, FunctionApprovalRequestContent):
                raise ValueError(f"Unexpected request type: {type(event.data)}")

            args = json.dumps(event.data.function_call.parse_arguments(), indent=2)
            print(f"\n Approval Required: {event.data.function_call.name}")
            print(f"Arguments:\n{args}")

            # Auto-approve for demonstration purposes
            print("Approved\n")
            responses[event.request_id] = event.data.create_response(approved=True)

        # Check for completion
        if outputs := events.get_outputs():
            output = outputs[0]
            break

    print("\n Assistant Response:")
    print(output)


if __name__ == "__main__":
    asyncio.run(simulate_user_query_workflow())
