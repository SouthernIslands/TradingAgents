import os
from typing import List, Iterable
import chromadb
from chromadb.config import Settings
from openai import OpenAI
import numpy as np


def _chunk_text(text: str, max_tokens_per_chunk: int = 7000, chars_per_token: int = 4) -> List[str]:
    """
    Chunk text for embeddings to avoid token overflows.
    Uses a simple chars-per-token heuristic; breaks on character boundaries.
    """
    char_limit = max_tokens_per_chunk * chars_per_token
    if len(text) <= char_limit:
        return [text]
    chunks = []
    for i in range(0, len(text), char_limit):
        chunks.append(text[i : i + char_limit])
    return chunks


def _batch_chunks(chunks: List[str], max_tokens_per_request: int = 280_000, chars_per_token: int = 4) -> Iterable[List[str]]:
    """
    Group chunks so each embeddings request stays under the per-request token cap.
    """
    batch: List[str] = []
    batch_tokens = 0
    for chunk in chunks:
        chunk_tokens = max(1, len(chunk) // chars_per_token)
        if batch and batch_tokens + chunk_tokens > max_tokens_per_request:
            yield batch
            batch = []
            batch_tokens = 0
        batch.append(chunk)
        batch_tokens += chunk_tokens
    if batch:
        yield batch


def _ensure_v1_suffix(url: str, fallback: str) -> str:
    """Ensure OpenAI-compatible endpoints include /v1."""
    base = url or fallback
    base = base.rstrip("/")
    if not base.endswith("/v1"):
        base = f"{base}/v1"
    return base


class FinancialSituationMemory:
    def __init__(self, name, config):
        provider = config.get("llm_provider", "openai").lower()
        backend_url = config.get("backend_url")

        # Default to OpenAI embeddings; fall back to Ollama locally; use OpenAI for providers without embeddings.
        embedding_model = "text-embedding-3-small"
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = _ensure_v1_suffix(backend_url, "https://api.openai.com/v1")

        if provider == "ollama":
            embedding_model = "nomic-embed-text"
            base_url = _ensure_v1_suffix(backend_url, "http://localhost:11434/v1")
            api_key = None
        elif provider == "openrouter":
            api_key = os.getenv("OPENROUTER_API_KEY") or api_key
        elif provider not in ("openai", "openrouter", "ollama"):
            # DeepSeek/Gemini/Anthropic lack embeddings; use OpenAI as a dedicated embeddings backend.
            base_url = _ensure_v1_suffix(None, "https://api.openai.com/v1")
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError(
                    "OPENAI_API_KEY is required for embeddings when using this provider."
                )

        self.embedding = embedding_model
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.chroma_client = chromadb.Client(Settings(allow_reset=True))
        self.situation_collection = self.chroma_client.create_collection(name=name)

    def get_embedding(self, text):
        """Get OpenAI embedding for a text"""
        
        chunks = _chunk_text(str(text))
        vectors: List[List[float]] = []
        for batch in _batch_chunks(chunks):
            response = self.client.embeddings.create(model=self.embedding, input=batch)
            vectors.extend(item.embedding for item in response.data)
        if len(vectors) == 1:
            return vectors[0]
        # Average pooled embedding across chunks
        return np.mean(np.array(vectors), axis=0).tolist()

    def add_situations(self, situations_and_advice):
        """Add financial situations and their corresponding advice. Parameter is a list of tuples (situation, rec)"""

        situations = []
        advice = []
        ids = []
        embeddings = []

        offset = self.situation_collection.count()

        for i, (situation, recommendation) in enumerate(situations_and_advice):
            situations.append(situation)
            advice.append(recommendation)
            ids.append(str(offset + i))
            embeddings.append(self.get_embedding(situation))

        self.situation_collection.add(
            documents=situations,
            metadatas=[{"recommendation": rec} for rec in advice],
            embeddings=embeddings,
            ids=ids,
        )

    def get_memories(self, current_situation, n_matches=1):
        """Find matching recommendations using OpenAI embeddings"""
        query_embedding = self.get_embedding(current_situation)

        results = self.situation_collection.query(
            query_embeddings=[query_embedding],
            n_results=n_matches,
            include=["metadatas", "documents", "distances"],
        )

        matched_results = []
        for i in range(len(results["documents"][0])):
            matched_results.append(
                {
                    "matched_situation": results["documents"][0][i],
                    "recommendation": results["metadatas"][0][i]["recommendation"],
                    "similarity_score": 1 - results["distances"][0][i],
                }
            )

        return matched_results


if __name__ == "__main__":
    # Example usage
    matcher = FinancialSituationMemory()

    # Example data
    example_data = [
        (
            "High inflation rate with rising interest rates and declining consumer spending",
            "Consider defensive sectors like consumer staples and utilities. Review fixed-income portfolio duration.",
        ),
        (
            "Tech sector showing high volatility with increasing institutional selling pressure",
            "Reduce exposure to high-growth tech stocks. Look for value opportunities in established tech companies with strong cash flows.",
        ),
        (
            "Strong dollar affecting emerging markets with increasing forex volatility",
            "Hedge currency exposure in international positions. Consider reducing allocation to emerging market debt.",
        ),
        (
            "Market showing signs of sector rotation with rising yields",
            "Rebalance portfolio to maintain target allocations. Consider increasing exposure to sectors benefiting from higher rates.",
        ),
    ]

    # Add the example situations and recommendations
    matcher.add_situations(example_data)

    # Example query
    current_situation = """
    Market showing increased volatility in tech sector, with institutional investors 
    reducing positions and rising interest rates affecting growth stock valuations
    """

    try:
        recommendations = matcher.get_memories(current_situation, n_matches=2)

        for i, rec in enumerate(recommendations, 1):
            print(f"\nMatch {i}:")
            print(f"Similarity Score: {rec['similarity_score']:.2f}")
            print(f"Matched Situation: {rec['matched_situation']}")
            print(f"Recommendation: {rec['recommendation']}")

    except Exception as e:
        print(f"Error during recommendation: {str(e)}")
