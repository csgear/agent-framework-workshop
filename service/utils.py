"""
Workshop Utilities

Common helper functions used across all workshop notebooks.
"""

import os
from agent_framework import ChatClientProtocol
from agent_framework.azure import AzureOpenAIChatOptions
from dotenv import load_dotenv


def validate_env(required_vars: list[str] | None = None) -> bool:
    """
    Validate that required environment variables are set.

    Args:
        required_vars: List of required environment variable names.
                      If None, uses default Azure OpenAI variables.

    Returns:
        True if all required variables are set, False otherwise.

    Example:
        >>> from utils import validate_env
        >>> validate_env()  # Uses default Azure OpenAI vars
        >>> validate_env(["AZURE_OPENAI_ENDPOINT", "CUSTOM_VAR"])  # Custom vars
    """
    # Load environment variables from .env file
    load_dotenv()

    # Default required variables for Azure OpenAI
    if required_vars is None:
        required_vars = [
            "AZURE_OPENAI_ENDPOINT",
            "AZURE_OPENAI_API_KEY",
            "AZURE_OPENAI_API_VERSION",
            "AZURE_OPENAI_CHAT_DEPLOYMENT_NAME"
        ]

    # Check for missing variables
    missing = [var for var in required_vars if not os.getenv(var)]

    if missing:
        print("❌ Missing required environment variables:")
        for var in missing:
            print(f"   - {var}")
        print("\n📝 Please create a .env file with these variables or set them in your environment.")
        return False
    else:
        print("✅ Setup validated! All required environment variables are set.")
        return True


async def setup_chat_client() -> ChatClientProtocol[AzureOpenAIChatOptions]:
    """Create and return an initialized AzureOpenAIChatClient."""
    from agent_framework.azure import AzureOpenAIChatClient
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_key = os.getenv("AZURE_OPENAI_KEY")
    deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION")

    client = AzureOpenAIChatClient(
        endpoint=endpoint,
        api_key=api_key,
        api_version=api_version,
        deployment_name=deployment
    )

    try:
        await client.get_response(messages="ping")
        print("Azure OpenAI Chat Client successfully initialized.")
    except Exception as e:
        print(f"Connection failed: {e}")

    return client
