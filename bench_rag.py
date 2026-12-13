import asyncio
import inspect
import statistics
import time
from pathlib import Path

from app.config import Settings
from app.core.embeddings import EmbeddingService
from app.core.vector_store import VectorStoreService
from app.ingestion.pipeline import IngestionService
from app.schemas.documents import IngestRequest

DOCS_TO_INGEST = [
    "examples/sample_policy.md",
    "docs/documentation.md",
    "docs/release_notes_v1.0.0.md",
    "README.md",
]

TEST_QUERIES = [
    # 17 In-Scope Queries
    ("What FAISS index type is used for vector similarity search?", "IndexFlatIP"),
    ("What is the default similarity threshold for retrieval?", "0.7"),
    ("How does the system compute cosine similarity with FAISS?", "normaliz"),
    ("What embedding model and dimension are configured?", "embedding"),
    ("How are documents split into chunks during ingestion?", "chunk"),
    ("What API endpoints does the FastAPI backend expose?", "api"),
    ("How does the embedding cache avoid redundant API calls?", "cache"),
    ("What happens when no retrieved chunks meet the similarity threshold?", "threshold"),
    ("How is the FAISS index persisted to disk?", "faiss"),
    ("What are the system requirements and setup steps?", "install"),
    ("What is included in release v1.0.0?", "1.0.0"),
    ("How does metadata filtering work during vector search?", "filter"),
    ("What LLM model is used to generate grounded answers?", "gpt"),
    ("How does the ingestion pipeline handle duplicate documents?", "hash"),
    ("What does the sample company policy say?", "policy"),
    ("What are the remote work or leave guidelines in the policy?", "policy"),
    ("How is the frontend built and connected to the backend?", "react"),
    # 8 Out-of-Scope / Unanswerable Queries
    ("What is the traditional recipe for Hyderabadi chicken biryani?", None),
    ("Who won the 2022 FIFA World Cup final in Qatar?", None),
    ("What is the boiling point of liquid nitrogen in Kelvin?", None),
    ("How do I fix a flat tire on a 2018 Honda Civic?", None),
    ("What are the symptoms of vitamin D deficiency in adults?", None),
    ("Explain the plot of Shakespeare's play Macbeth.", None),
    ("What is the current exchange rate between Japanese Yen and Euro?", None),
    ("Which planet in the solar system has the most moons?", None),
]


def build_ingestion_service(vs, emb_service, settings):
    params = inspect.signature(IngestionService.__init__).parameters
    kwargs = {}
    for name in params:
        if name == "self":
            continue
        if "vector" in name or "store" in name:
            kwargs[name] = vs
        elif "embed" in name:
            kwargs[name] = emb_service
        elif "setting" in name:
            kwargs[name] = settings
    return IngestionService(**kwargs)


async def main():
    settings = Settings()
    emb_service = EmbeddingService(settings=settings)
    vs = VectorStoreService(settings=settings)
    ing_service = build_ingestion_service(vs, emb_service, settings)

    stats = vs.get_stats()
    if stats.get("total_chunks", 0) == 0:
        print("FAISS index is empty — ingesting repository docs...")
        for rel_path in DOCS_TO_INGEST:
            p = Path(rel_path)
            if p.exists():
                text = p.read_text(encoding="utf-8", errors="ignore")
                req = IngestRequest(
                    document_type="markdown",
                    content=text,
                    metadata={"source": rel_path, "filename": p.name},
                )
                res = await ing_service.ingest(req, emb_service, vs)
                print(f"  Ingested {rel_path} -> {res}")
        stats = vs.get_stats()

    index_type = type(vs._index).__name__ if vs._index is not None else "None"
    ntotal = vs._index.ntotal if vs._index is not None else 0
    total_docs = len(vs.get_all_documents())

    print("\n" + "=" * 76)
    print("1. INDEX & CORPUS STATS")
    print("=" * 76)
    print(f"  FAISS Index Type : {index_type} (L2-normalized -> exact cosine similarity)")
    print(f"  Documents        : {total_docs}")
    print(f"  Total Chunks     : {ntotal} (stats={stats})")
    print(f"  Config Threshold : {settings.similarity_threshold} | Top-K: {settings.top_k}")

    print("\nEmbedding 25 test queries...")
    query_embeddings = []
    emb_times_ms = []
    for q, _ in TEST_QUERIES:
        t0 = time.perf_counter()
        vec = await emb_service.get_query_embedding(q)
        emb_times_ms.append((time.perf_counter() - t0) * 1000)
        query_embeddings.append(vec)

    # Warmup + 100 pure FAISS searches
    await vs.similarity_search(query_embeddings[0], top_k=settings.top_k, similarity_threshold=0.0)
    search_times_ms = []
    for _ in range(4):
        for vec in query_embeddings:
            t0 = time.perf_counter()
            await vs.similarity_search(vec, top_k=settings.top_k, similarity_threshold=0.0)
            search_times_ms.append((time.perf_counter() - t0) * 1000)

    search_times_ms.sort()
    p50 = statistics.median(search_times_ms)
    p95 = search_times_ms[int(0.95 * len(search_times_ms)) - 1]
    mean_ms = statistics.mean(search_times_ms)

    print("\n" + "=" * 76)
    print(f"2. RETRIEVAL LATENCY (n={len(search_times_ms)} FAISS searches, top_k={settings.top_k})")
    print("=" * 76)
    print(f"  FAISS Search p50 : {p50:.3f} ms")
    print(f"  FAISS Search p95 : {p95:.3f} ms")
    print(f"  FAISS Search Avg : {mean_ms:.3f} ms")
    print(f"  Query Embed p50  : {statistics.median(emb_times_ms):.1f} ms (OpenAI API / cache)")

    raw_results = []
    for (q, expected), vec in zip(TEST_QUERIES, query_embeddings):
        hits = await vs.similarity_search(vec, top_k=settings.top_k, similarity_threshold=0.0)
        top_score = hits[0].score if hits else 0.0
        raw_results.append((q, expected, top_score, hits))

    print("\n" + "=" * 76)
    print("3. TOP-K HIT RATE & COSINE THRESHOLD SWEEP (17 In-Scope | 8 Out-of-Scope)")
    print("=" * 76)
    print(f"{'Threshold':<10} | {'In-Scope Hit Rate':<20} | {'OOS Rejection Rate':<20} | {'Overall Acc'}")
    print("-" * 76)

    in_scope_total = sum(1 for _, exp, _, _ in raw_results if exp is not None)
    oos_total = sum(1 for _, exp, _, _ in raw_results if exp is None)

    for th in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        in_hits = 0
        oos_rejected = 0
        for q, expected, top_score, hits in raw_results:
            passed = [h for h in hits if h.score >= th]
            if expected is not None:
                if passed:
                    in_hits += 1
            else:
                if not passed:
                    oos_rejected += 1
        overall = (in_hits + oos_rejected) / len(raw_results) * 100
        marker = "  <-- current" if th == 0.70 else ""
        print(
            f"{th:<10.2f} | {in_hits:2d}/{in_scope_total} ({in_hits/in_scope_total*100:5.1f}%)        | "
            f"{oos_rejected:2d}/{oos_total} ({oos_rejected/oos_total*100:5.1f}%)        | {overall:5.1f}%{marker}"
        )

    in_scores = [s for _, e, s, _ in raw_results if e is not None]
    oos_scores = [s for _, e, s, _ in raw_results if e is None]
    print("\n=== Top-1 Score Distribution ===")
    print(f"  In-Scope top-1 scores     : min={min(in_scores):.3f}, median={statistics.median(in_scores):.3f}, max={max(in_scores):.3f}")
    print(f"  Out-of-Scope top-1 scores : min={min(oos_scores):.3f}, median={statistics.median(oos_scores):.3f}, max={max(oos_scores):.3f}")


if __name__ == "__main__":
    asyncio.run(main())
