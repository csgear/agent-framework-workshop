from utils import validate_env
import os
import sys
import asyncio
from agent_framework import MCPStreamableHTTPTool
from agent_framework.azure import AzureOpenAIChatClient

from utils import setup_chat_client


async def chat_agent_with_simple_interaction(client):
    simple_agent = client.as_agent(
        instructions="You are an AI assistant that helps users with their questions.",
        name="AI_Assistant"
    )

    response = await simple_agent.run("What's the capital of Latvia?")
    print("Full response:", response.text)

    # Streaming run
    print("\nStreaming response:")
    async for chunk in simple_agent.run_stream("Explain why having a capital for a country is important in two short sentences.", 
            max_tokens=30):
        # Each chunk is a partial piece of the model's output
        if chunk.text:
                print(chunk.text, end="", flush=True)
    print()


async def chat_agent_with_mcp_interaction(client):
    async with MCPStreamableHTTPTool(
        name="Microsoft Learn",
        url="https://learn.microsoft.com/api/mcp",
        chat_client=client
    ) as mcp_tool:
        mcp_agent = client.as_agent(
            instructions="You are an AI assistant that helps users find relevant Microsoft Learn modules based on their questions.",
            name="MCP_Agent",
            tools=[mcp_tool]
        )

        response = await mcp_agent.run("I want to learn about Azure OpenAI. Can you recommend a Microsoft Learn module?")
        print("Full response:", response.text)


async def main():
    client = await setup_client()
    # await chat_agent_with_simple_interaction(client)
    await chat_agent_with_mcp_interaction(client)


if __name__ == "__main__":
    asyncio.run(main())