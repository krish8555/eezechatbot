import time
from collections import defaultdict

# in-memory stats storage
# in a real app this would be a database
_stats: dict[str, dict] = defaultdict(lambda: {
    "total_messages": 0,
    "latencies_ms": [],
    "total_prompt_tokens": 0,
    "total_completion_tokens": 0,
    "unanswered_count": 0,
})

# rough pricing for gpt-4o-mini (per 1K tokens)
# these are from the openai pricing page, might be outdated
PROMPT_COST_PER_1K = 0.00015
COMPLETION_COST_PER_1K = 0.0006


def record_message(bot_id: str, latency_ms: float, usage: dict, was_unanswered: bool):
    """Record stats for a single chat message."""
    stats = _stats[bot_id]
    stats["total_messages"] += 1
    stats["latencies_ms"].append(latency_ms)
    stats["total_prompt_tokens"] += usage.get("prompt_tokens", 0)
    stats["total_completion_tokens"] += usage.get("completion_tokens", 0)
    if was_unanswered:
        stats["unanswered_count"] += 1


def get_stats(bot_id: str) -> dict:
    """Get stats for a specific bot."""
    stats = _stats[bot_id]

    avg_latency = 0.0
    if stats["latencies_ms"]:
        avg_latency = sum(stats["latencies_ms"]) / len(stats["latencies_ms"])

    estimated_cost = (
        (stats["total_prompt_tokens"] / 1000) * PROMPT_COST_PER_1K
        + (stats["total_completion_tokens"] / 1000) * COMPLETION_COST_PER_1K
    )

    return {
        "total_messages": stats["total_messages"],
        "avg_response_latency_ms": round(avg_latency, 2),
        "estimated_cost_usd": round(estimated_cost, 6),
        "unanswered_count": stats["unanswered_count"],
    }
