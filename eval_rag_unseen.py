import asyncio
import statistics
import time

from app.config import Settings
from app.core.embeddings import EmbeddingService
from app.core.vector_store import VectorStoreService

# 50 BRAND-NEW UNSEEN TEST QUERIES (never used during 0.52 threshold calibration)
# 30 In-Scope (True) | 20 Out-of-Scope (False)
UNSEEN_TEST_QUERIES = [
    # --- 30 In-Scope ---
    ("How do I configure the chunk size and overlap?", True),
    ("Which file formats can be uploaded to the ingestion pipeline?", True),
    ("How does the system prevent duplicate documents from being indexed?", True),
    ("What HTTP status or response is returned when no relevant context is found?", True),
    ("How are vector dimensions validated when loading the FAISS index?", True),
    ("Where are uploaded files and persisted FAISS indices stored on disk?", True),
    ("How does the semantic chunker handle long markdown sections?", True),
    ("What environment variables are required to start the FastAPI server?", True),
    ("How can a previously ingested document be deleted from the vector store?", True),
    ("What health check endpoints are available for monitoring the services?", True),
    ("How does the retriever combine vector search results with the LLM prompt?", True),
    ("What logging framework or log level settings does the backend use?", True),
    ("How is the React frontend configured to communicate with the FastAPI API?", True),
    ("What is the purpose of the embedding cache directory?", True),
    ("How does metadata filtering restrict which chunks are returned?", True),
    ("What Pydantic schemas define the query request and response?", True),
    ("How are documents assigned a unique document_id during ingestion?", True),
    ("What happens if the FAISS index file does not exist on startup?", True),
    ("How does the system handle batch embedding generation?", True),
    ("What are the steps to run the frontend development server with Vite?", True),
    ("How are citations or source references included in RAG answers?", True),
    ("What temperature and max_tokens defaults are used for LLM generation?", True),
    ("How does the sample policy define working hours or employee expectations?", True),
    ("What is the policy on paid time off or vacation requests?", True),
    ("How are expenses or reimbursements handled according to the company policy?", True),
    ("What security or data privacy guidelines are mentioned in the policy?", True),
    ("What new features were shipped in version 1.0.0?", True),
    ("How do I run the example RAG test script?", True),
    ("What dependencies are listed in requirements.txt for the backend?", True),
    ("How does the vector store normalize vectors before adding them to FAISS?", True),
    # --- 20 Out-of-Scope ---
    ("How do I bake sourdough bread from scratch?", False),
    ("What is the capital city of Iceland?", False),
    ("Who directed the movie Interstellar?", False),
    ("How many players are on a standard cricket team?", False),
    ("What is the chemical formula for sulfuric acid?", False),
    ("How do you tune a six-string acoustic guitar?", False),
    ("What caused the fall of the Western Roman Empire?", False),
    ("How long does it take light to travel from the Sun to Earth?", False),
    ("What are the rules of castling in chess?", False),
    ("How do I grow tomatoes in a small balcony pot?", False),
    ("Who painted the Mona Lisa?", False),
    ("What is the largest desert on Earth?", False),
    ("How do you calculate compound interest on a home mortgage?", False),
    ("What programming language was Minecraft originally written in?", False),
    ("How many bones are in the adult human body?", False),
    ("What is the difference between a hurricane and a typhoon?", False),
    ("How do I train a puppy to sit and stay?", False),
    ("What is the tallest mountain in Africa?", False),
    ("Who wrote the novel Dune?", False),
    ("What are the main ingredients in traditional Japanese miso soup?", False),
]

CALIBRATED_THRESHOLD = 0.52


async def main():
    settings = Settings()
    emb_service = EmbeddingService(settings=settings)
    vs = VectorStoreService(settings=settings)

    in_tp = 0
    oos_tn = 0
    in_scores = []
    oos_scores = []
    e2e_retrieval_ms = []
    faiss_only_ms = []
    errors = []

    for query, is_in_scope in UNSEEN_TEST_QUERIES:
        t_start = time.perf_counter()
        vec = await emb_service.get_query_embedding(query)
        t_faiss_start = time.perf_counter()
        hits = await vs.similarity_search(
            vec, top_k=settings.top_k, similarity_threshold=CALIBRATED_THRESHOLD
        )
        t_end = time.perf_counter()

        e2e_retrieval_ms.append((t_end - t_start) * 1000)
        faiss_only_ms.append((t_end - t_faiss_start) * 1000)

        # Also grab raw top-1 score for diagnostics
        raw_hits = await vs.similarity_search(vec, top_k=1, similarity_threshold=0.0)
        top1 = raw_hits[0].score if raw_hits else 0.0

        if is_in_scope:
            in_scores.append(top1)
            if hits:
                in_tp += 1
            else:
                errors.append(("FN (missed in-scope)", top1, query))
        else:
            oos_scores.append(top1)
            if not hits:
                oos_tn += 1
            else:
                errors.append(("FP (passed OOS)", top1, query))

    n_in = sum(1 for _, x in UNSEEN_TEST_QUERIES if x)
    n_oos = len(UNSEEN_TEST_QUERIES) - n_in
    overall = (in_tp + oos_tn) / len(UNSEEN_TEST_QUERIES) * 100

    e2e_retrieval_ms.sort()
    faiss_only_ms.sort()

    print("=" * 78)
    print(f"UNSEEN TEST SET EVALUATION (n={len(UNSEEN_TEST_QUERIES)} | fixed threshold={CALIBRATED_THRESHOLD})")
    print("=" * 78)
    print(f"  In-Scope Hit Rate   : {in_tp}/{n_in} ({in_tp/n_in*100:.1f}%)")
    print(f"  OOS Rejection Rate  : {oos_tn}/{n_oos} ({oos_tn/n_oos*100:.1f}%)")
    print(f"  Overall Accuracy    : {in_tp+oos_tn}/{len(UNSEEN_TEST_QUERIES)} ({overall:.1f}%)")
    print(f"  In-Scope top-1      : min={min(in_scores):.3f}, med={statistics.median(in_scores):.3f}, max={max(in_scores):.3f}")
    print(f"  OOS top-1           : min={min(oos_scores):.3f}, med={statistics.median(oos_scores):.3f}, max={max(oos_scores):.3f}")
    print("-" * 78)
    print(f"  E2E Retrieval (Embed + FAISS) p50 : {statistics.median(e2e_retrieval_ms):.1f} ms | p95 : {e2e_retrieval_ms[int(0.95*len(e2e_retrieval_ms))-1]:.1f} ms")
    print(f"  FAISS Search Only             p50 : {statistics.median(faiss_only_ms):.2f} ms | p95 : {faiss_only_ms[int(0.95*len(faiss_only_ms))-1]:.2f} ms")
    if errors:
        print("-" * 78)
        print("  Misclassified queries:")
        for kind, sc, q in errors:
            print(f"    [{kind}] score={sc:.3f} | {q}")


if __name__ == "__main__":
    asyncio.run(main())
