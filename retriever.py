"""
Merged retriever across Chroma collections:
- faq     : FAQ entries (1 doc per entry)
- tickets : resolved support tickets (1 doc per ticket)
- guides  : PDF guide chunks (split at ingest)
"""

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.runnables import RunnableLambda

from chroma_db import ensure_chroma_db

# ── Config ───────────────────────────────────────────────────────────────────
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 1.2


# ── Build Retriever ──────────────────────────────────────────────────────────
def build_retriever(
    k_faq: int = 3,
    k_tickets: int = 3,
    k_guides: int = 3,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
) -> RunnableLambda:
    """Create a merged retriever across FAQ, tickets, and guides collections."""
    chroma_dir = str(ensure_chroma_db())
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    faq_store = Chroma(
        collection_name="faq",
        embedding_function=embeddings,
        persist_directory=chroma_dir,
    )
    tickets_store = Chroma(
        collection_name="tickets",
        embedding_function=embeddings,
        persist_directory=chroma_dir,
    )
    guides_store = Chroma(
        collection_name="guides",
        embedding_function=embeddings,
        persist_directory=chroma_dir,
    )

    def retrieve(query_input: str | dict) -> dict:
        if isinstance(query_input, dict):
            query = str(query_input.get("query", "")).strip()
            per_source_k = int(query_input.get("k", k_faq))
            active_k_faq = int(query_input.get("k_faq", per_source_k))
            active_k_tickets = int(query_input.get("k_tickets", per_source_k))
            active_k_guides = int(query_input.get("k_guides", per_source_k))
            active_threshold = float(query_input.get("threshold", similarity_threshold))
        else:
            query = str(query_input).strip()
            active_k_faq = k_faq
            active_k_tickets = k_tickets
            active_k_guides = k_guides
            active_threshold = similarity_threshold

        if not query:
            return {"fallback": True, "docs": [], "best_score": None}

        faq_results = faq_store.similarity_search_with_score(query, k=active_k_faq)
        ticket_results = tickets_store.similarity_search_with_score(query, k=active_k_tickets)
        guide_results = guides_store.similarity_search_with_score(query, k=active_k_guides)

        all_results = faq_results + ticket_results + guide_results
        if not all_results:
            return {"fallback": True, "docs": [], "best_score": None}

        # Chroma returns L2 distance (lower = more similar)
        all_results.sort(key=lambda item: item[1])
        best_score = float(all_results[0][1])

        if best_score > active_threshold:
            return {"fallback": True, "docs": [], "best_score": best_score}

        docs = []
        for doc, score in all_results:
            doc.metadata = dict(doc.metadata)
            doc.metadata["score"] = round(float(score), 4)
            docs.append(doc)

        return {"fallback": False, "docs": docs, "best_score": best_score}

    return RunnableLambda(retrieve)


# ── Quick Test ───────────────────────────────────────────────────────────────
def get_retrieval_result(query: str) -> dict:
    """Run a single retrieval query against the configured collections."""
    retriever = build_retriever()
    return retriever.invoke(query)
