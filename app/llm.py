import os
import json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT_TEMPLATE = """You are a helpful assistant that answers questions based ONLY on the provided context.
If the answer is not found in the context below, you MUST say: "I could not find the answer to that in the provided documents."
Do not make up information. Do not use any outside knowledge. Only use what is in the context.

Context from the knowledge base:
{context}
"""


def build_messages(
    context_chunks: list[str],
    user_message: str,
    conversation_history: list[dict],
) -> list[dict]:
    """Build the message list for the LLM call."""
    context = "\n\n---\n\n".join(context_chunks)
    system_message = SYSTEM_PROMPT_TEMPLATE.format(context=context)

    messages = [{"role": "system", "content": system_message}]

    # add conversation history (last 10 messages to keep context window small)
    # TODO: should probably limit this by token count instead
    for msg in conversation_history[-20:]:
        if msg.get("role") in ("user", "assistant"):
            messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({"role": "user", "content": user_message})
    return messages


def call_llm(messages: list[dict]) -> tuple[str, dict]:
    """Call the LLM and return the response text and usage info."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0.3,
        max_tokens=1024,
    )

    text = response.choices[0].message.content
    usage = {
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
    }
    return text, usage


def call_llm_stream(messages: list[dict]):
    """Call the LLM with streaming enabled. Yields chunks of text."""
    stream = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0.3,
        max_tokens=1024,
        stream=True,
    )

    for chunk in stream:
        if chunk.choices[0].delta.content is not None:
            yield chunk.choices[0].delta.content


NO_CONTEXT_RESPONSE = (
    "I could not find any relevant information in the knowledge base "
    "to answer your question. Please try rephrasing or make sure the "
    "topic is covered in the uploaded documents."
)
