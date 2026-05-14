"""
Chainlit UI for the Software Engineering Research Agent.

Run with: chainlit run ui/app.py
"""

import uuid
from typing import Any

import chainlit as cl
from langchain_core.messages import HumanMessage

from agent.graph import build_agent, get_langfuse_callback

# Build agent once at module load — checkpointer is shared across sessions
_graph, _checkpointer = build_agent()


@cl.on_chat_start
async def on_chat_start():
    """Initialize a new chat session with a unique thread ID."""
    thread_id = str(uuid.uuid4())
    cl.user_session.set("thread_id", thread_id)

    await cl.Message(
        content=(
            "**Software Engineering Research Agent**\n\n"
            "I can help you:\n"
            "- Research libraries, APIs, and frameworks\n"
            "- Debug errors and find solutions\n"
            "- Compare technical approaches with trade-offs\n"
            "- Verify code by actually running it\n\n"
            "What are you working on?"
        )
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    """Handle incoming user messages and stream agent responses."""
    thread_id = cl.user_session.get("thread_id")

    config: dict[str, Any] = {"configurable": {"thread_id": thread_id}}

    langfuse_cb = get_langfuse_callback()
    if langfuse_cb:
        config["callbacks"] = [langfuse_cb]

    input_state = {"messages": [HumanMessage(content=message.content)]}

    response_msg = cl.Message(content="")
    await response_msg.send()

    try:
        # stream_mode="messages" yields (message_chunk, metadata) tuples
        async for chunk, metadata in _graph.astream(
            input_state, config=config, stream_mode="messages"
        ):
            # Only stream AI tokens, skip tool messages and human echoes
            if (
                hasattr(chunk, "content")
                and chunk.content
                and chunk.__class__.__name__ == "AIMessageChunk"
            ):
                await response_msg.stream_token(chunk.content)

            # Show tool calls as steps
            if hasattr(chunk, "tool_calls") and chunk.tool_calls:
                for tc in chunk.tool_calls:
                    tool_name = tc.get("name", "tool")
                    tool_args = tc.get("args", {})
                    async with cl.Step(name=tool_name, type="tool") as step:
                        if tool_name == "web_search":
                            step.input = tool_args.get("query", str(tool_args))
                        elif tool_name == "python_repl":
                            step.input = tool_args.get("code", str(tool_args))
                        else:
                            step.input = str(tool_args)

    except Exception as e:
        error_message = _classify_error(e)
        await response_msg.update()
        await cl.Message(content=f"**Error:** {error_message}").send()
        return

    await response_msg.update()


def _classify_error(error: Exception) -> str:
    """Map exceptions to user-friendly messages for graceful failure handling."""
    error_str = str(error).lower()

    if "api key" in error_str or "authentication" in error_str or "401" in error_str:
        return "API key issue. Check that GROQ_API_KEY and TAVILY_API_KEY are set correctly in your .env file."
    elif "rate limit" in error_str or "429" in error_str:
        return "Rate limit hit. Please wait a moment and try again."
    elif "timeout" in error_str or "timed out" in error_str:
        return "Request timed out. Try breaking your question into smaller steps."
    elif "context length" in error_str or "token" in error_str:
        return "Message too long for model context. Try starting a new chat session."
    else:
        return f"Unexpected error: {str(error)}. Please try again."
