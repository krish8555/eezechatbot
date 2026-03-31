from pydantic import BaseModel, Field
from typing import Optional, List


class UploadRequest(BaseModel):
    content: str = Field(..., description="Text content or a URL to fetch")
    source_type: str = Field(
        ..., description="Either 'text' or 'url'", pattern="^(text|url)$"
    )


class UploadResponse(BaseModel):
    bot_id: str
    chunks_created: int
    message: str


class ChatRequest(BaseModel):
    bot_id: str
    user_message: str
    conversation_history: list[dict] = Field(default_factory=list)


class ChatResponse(BaseModel):
    bot_id: str
    response: str
    sources_used: int


class BotStats(BaseModel):
    bot_id: str
    total_messages: int
    avg_response_latency_ms: float
    estimated_cost_usd: float
    unanswered_count: int
