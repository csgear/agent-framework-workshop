import sys
import asyncio
import os
from typing import Annotated


from agent_framework import ChatMessage, Role, ai_function

from agent_framework import (
    FunctionApprovalRequestContent
)

from agent_framework.azure import AzureOpenAIChatClient
from utils import setup_chat_client

@ai_function
def send_email_notification(recipient: Annotated[str, "Email address"]) -> str:
    """Send a simple notification email."""
    return f"Notification sent to {recipient}"


@ai_function(approval_mode="always_require")
def send_bulk_email(recipient_list: Annotated[str, "Comma-separated email addresses"]) -> str:
    """Send email to multiple recipients. Requires approval."""
    recipients = recipient_list.split(",")
    return f"Bulk email sent to {len(recipients)} recipients: {recipient_list}"


async def single_approval_flow(chat_client: AzureOpenAIChatClient):
    agent = chat_client.as_agent(
        chat_client=chat_client,
        name="EmailAgent",
        instructions="You are an email assistant. Use bulk email for multiple recipients.",
        tools=[send_email_notification, send_bulk_email],
    )

    result = await agent.run("Send an email to alice@example.com, bob@example.com, and charlie@example.com")

    if result.user_input_requests:
        print("Approval required:")
        for user_input_needed in result.user_input_requests:
            print(f"Function: {user_input_needed.function_call.name}")
            print(f"Arguments: {user_input_needed.function_call.arguments}")

    # Simulate approval
    user_approval = False

    # Create the approval response
    approval_message = ChatMessage(
        role=Role.USER,
        contents=[user_input_needed.create_response(user_approval)]
    )

    final_result = await agent.run([
        "Send an email to team@company.com, sales@company.com, and support@company.com",
        ChatMessage(role=Role.ASSISTANT, contents=[user_input_needed]),
        approval_message
    ])

    print(final_result.text)


if __name__ == "__main__":
    client = asyncio.run(setup_client())
    asyncio.run(single_approval_flow(client))
