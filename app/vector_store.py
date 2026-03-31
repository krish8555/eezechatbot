import os
import json
import chromadb
from chromadb.config import Settings
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_data")

chroma_client = chromadb.Client(Settings(
    persist_directory=PERSIST_DIR,
    anonymized_telemetry=False,
))


def get_embedding(text: str) -> list[float]:
    """Generate an embedding for a single piece of text using OpenAI."""
    # TODO: batch these calls for better performance
    response = client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding


def store_chunks(bot_id: str, chunks: list[str]) -> int:
    """Store text chunks with their embeddings in ChromaDB."""
    collection = chroma_client.get_or_create_collection(
        name=f"bot_{bot_id}",
        metadata={"bot_id": bot_id}
    )

    ids = []
    embeddings = []
    documents = []
    metadatas = []

    for i, chunk in enumerate(chunks):
        embedding = get_embedding(chunk)
        ids.append(f"{bot_id}_chunk_{i}")
        embeddings.append(embedding)
        documents.append(chunk)
        metadatas.append({"chunk_index": i, "bot_id": bot_id})

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )

    return len(chunks)


def retrieve_relevant_chunks(bot_id: str, query: str, top_k: int = 5) -> list[str]:
    """Find the most relevant chunks for a query from a specific bot's collection."""
    # get top 3 most relevant chunks
    try:
        collection = chroma_client.get_collection(name=f"bot_{bot_id}")
    except Exception:
        return []

    query_embedding = get_embedding(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    if results and results["documents"]:
        return results["documents"][0]

    return []


def bot_collection_exists(bot_id: str) -> bool:
    """Check if a bot's collection exists in ChromaDB."""
    try:
        chroma_client.get_collection(name=f"bot_{bot_id}")
        return True
    except Exception:
        return False
