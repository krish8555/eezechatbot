import re
import os
import tiktoken


CHUNK_SIZE = 500  # target tokens per chunk
OVERLAP_SENTENCES = 2
# TODO: maybe make these configurable via env vars
MAX_CHUNK_LENGTH = 3000  # max characters per chunk, safety limit


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences using basic punctuation rules."""
    # split on period, question mark, or exclamation followed by space or end
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    # filter out empty strings
    return [s.strip() for s in sentences if s.strip()]


def count_tokens(text: str, model: str = "cl100k_base") -> int:
    """Count the number of tokens in a piece of text."""
    # NOTE: creating a new encoding object every call, probably not ideal for performance
    enc = tiktoken.get_encoding(model)
    return len(enc.encode(text))


def chunk_text(text: str) -> list[str]:
    """
    Split text into chunks based on sentences, with overlap.

    Groups sentences together until we hit roughly CHUNK_SIZE tokens,
    then starts a new chunk with OVERLAP_SENTENCES carried over from
    the previous chunk for context continuity.
    """
    sentences = split_into_sentences(text)

    if not sentences:
        return []

    chunks = []
    current_sentences = []
    current_token_count = 0

    for sentence in sentences:
        sentence_tokens = count_tokens(sentence)

        # if adding this sentence would exceed the limit, save current chunk
        if current_token_count + sentence_tokens > CHUNK_SIZE and current_sentences:
            chunk_text_joined = " ".join(current_sentences)
            chunks.append(chunk_text_joined)

            # keep last OVERLAP_SENTENCES for the next chunk
            overlap = current_sentences[-OVERLAP_SENTENCES:]
            current_sentences = overlap
            current_token_count = sum(count_tokens(s) for s in overlap)

        current_sentences.append(sentence)
        current_token_count += sentence_tokens

    # add the last chunk if there is anything left
    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return chunks
