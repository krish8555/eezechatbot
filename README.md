# EzeeChatBot - Minimal RAG Chatbot API

A backend API that lets users upload documents (text or URLs), builds a knowledge base from them, and provides a chatbot that answers questions grounded only in the uploaded content.

## Setup

### Prerequisites

- Python 3.10+
- An OpenAI API key

### Installation

```bash
git clone <your-repo-url>
cd ezeechatbot
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Configuration

Copy the example env file and add your API key:

```bash
cp .env.example .env
```

Edit `.env` and set your `OPENAI_API_KEY`.

### Running

```bash
uvicorn app.main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

## API Endpoints

### POST /upload

Upload text content or a URL to create a new knowledge base.

```json
{
  "content": "Your text content here...",
  "source_type": "text"
}
```

Or for a URL:

```json
{
  "content": "https://example.com/article",
  "source_type": "url"
}
```

Returns a `bot_id` to use in subsequent requests.

### POST /chat

Ask a question against a specific knowledge base.

```json
{
  "bot_id": "abc123",
  "user_message": "What is the main topic?",
  "conversation_history": []
}
```

Supports streaming responses via Server-Sent Events.

### GET /stats/{bot_id}

Returns usage stats for a bot: total messages, average latency, estimated token cost, and count of unanswered questions.

## Chunking Strategy

I went with sentence-based chunking with overlap instead of naive fixed-size splitting. Here is the reasoning:

- **Why not fixed character splits**: Cutting at arbitrary positions breaks sentences in the middle, which hurts retrieval quality. If a chunk ends halfway through a sentence, the embedding for that chunk will not capture the full meaning.

- **What I do instead**: I split the text into sentences first (using basic punctuation rules), then group sentences into chunks of roughly 500 tokens with a 2-sentence overlap between consecutive chunks. This keeps each chunk semantically coherent.

- **Overlap**: The 2-sentence overlap between chunks helps when an answer spans the boundary between two chunks. Without overlap, we might miss context that sits right at a split point.

- **Retrieval**: For each query, we retrieve the top 5 most similar chunks from the vector store and feed them to the LLM as context. This keeps the prompt size reasonable while still giving enough information for a good answer.

- **Metadata**: Each chunk stores its position index and the bot_id it belongs to, which helps with multi-bot isolation.

This is not perfect -- a more advanced approach would use something like recursive splitting based on document structure (headers, paragraphs) or even embedding-based semantic segmentation. But for a minimal API, sentence-level chunking with overlap gives a good balance between quality and simplicity.

## What I Would Do Differently

If I had more time or a larger scope:

- **Better document parsing**: Right now URL fetching just pulls raw text. I would add proper HTML parsing to handle different page structures, and support PDF uploads with something like PyMuPDF.

- **Async embedding generation**: For large documents, generating embeddings chunk by chunk is slow. I would batch the embedding calls and maybe process them in the background with a task queue.

- **Persistent storage**: ChromaDB stores data on disk, but for production I would move to something like Pinecone or Weaviate with proper backups and scaling.

- **Authentication**: There is no auth right now. In production each bot should be tied to an API key or user account.

- **Better cost tracking**: Currently I estimate token costs from the response usage data. A proper setup would log every API call to a database and calculate costs from there.

- **Rate limiting**: No rate limiting right now. Should add that before going to production.
