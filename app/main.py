import uuid
import time
import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from app.models import (
    UploadRequest,
    UploadResponse,
    ChatRequest,
    ChatResponse,
    BotStats,
)
from app.chunking import chunk_text
from app.vector_store import store_chunks, retrieve_relevant_chunks, bot_collection_exists
from app.fetcher import fetch_url_content
from app.llm import build_messages, call_llm, call_llm_stream, NO_CONTEXT_RESPONSE
from app.stats import record_message, get_stats

app = FastAPI(
    title="EzeeChatBot API",
    description="A minimal RAG chatbot API",
    version="1.0.0",
)


@app.post("/upload", response_model=UploadResponse)
async def upload_document(request: UploadRequest):
    """Upload text or a URL to create a new knowledge base."""

    # get the raw text
    if request.source_type == "url":
        try:
            text = await fetch_url_content(request.content)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to fetch URL: {str(e)}")
    else:
        text = request.content

    if not text or len(text.strip()) < 10:
        raise HTTPException(status_code=400, detail="Content is too short to process")

    # generate a unique bot id
    bot_id = uuid.uuid4().hex[:12]
    print(f"[DEBUG] generated bot_id: {bot_id}")

    # chunk the text
    chunks = chunk_text(text)

    if not chunks:
        raise HTTPException(status_code=400, detail="Could not create any chunks from the content")

    # store chunks with embeddings
    print(f"storing {len(chunks)} chunks for bot {bot_id}")
    try:
        num_stored = store_chunks(bot_id, chunks)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to store embeddings: {str(e)}")

    return UploadResponse(
        bot_id=bot_id,
        chunks_created=num_stored,
        message=f"Knowledge base created with {num_stored} chunks",
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Ask a question against a specific knowledge base."""
    # print(f"got message for bot: {request.bot_id}")

    if not bot_collection_exists(request.bot_id):
        raise HTTPException(status_code=404, detail=f"Bot '{request.bot_id}' not found")

    start = time.time()

    # retrieve relevant chunks
    chunks = retrieve_relevant_chunks(request.bot_id, request.user_message)

    # if no relevant chunks found, return a fallback message
    if not chunks:
        latency_ms = (time.time() - start) * 1000
        record_message(request.bot_id, latency_ms, {}, was_unanswered=True)
        return ChatResponse(
            bot_id=request.bot_id,
            response=NO_CONTEXT_RESPONSE,
            sources_used=0,
        )

    # build messages and call the LLM
    messages = build_messages(chunks, request.user_message, request.conversation_history)
    response_text, usage = call_llm(messages)

    latency_ms = (time.time() - start) * 1000

    # check if the bot said it could not find the answer
    was_unanswered = "could not find" in response_text.lower()

    record_message(request.bot_id, latency_ms, usage, was_unanswered=was_unanswered)

    return ChatResponse(
        bot_id=request.bot_id,
        response=response_text,
        sources_used=len(chunks),
    )


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Ask a question with streaming response (SSE)."""

    if not bot_collection_exists(request.bot_id):
        raise HTTPException(status_code=404, detail=f"Bot '{request.bot_id}' not found")

    chunks = retrieve_relevant_chunks(request.bot_id, request.user_message)

    if not chunks:
        async def no_context_stream():
            yield f"data: {NO_CONTEXT_RESPONSE}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(no_context_stream(), media_type="text/event-stream")

    messages = build_messages(chunks, request.user_message, request.conversation_history)

    def generate():
        for token in call_llm_stream(messages):
            yield f"data: {token}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/stats/{bot_id}", response_model=BotStats)
async def get_bot_stats(bot_id: str):
    """Get usage statistics for a specific bot."""

    if not bot_collection_exists(bot_id):
        raise HTTPException(status_code=404, detail=f"Bot '{bot_id}' not found")

    stats = get_stats(bot_id)
    return BotStats(bot_id=bot_id, **stats)


@app.get("/")
async def root():
    return {"message": "EzeeChatBot API is running", "docs": "/docs"}
