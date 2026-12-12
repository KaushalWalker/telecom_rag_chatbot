"""
Interactive Streamlit UI for the Telecom Customer Care RAG Chatbot.
Works both locally (with .env / local Chroma_store) and on Streamlit Cloud (with st.secrets).
"""

import html
import os
from datetime import datetime

os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import streamlit as st
from dotenv import load_dotenv

from chroma_db import ChromaDatabaseError
from rag_chain import (
    FALLBACK_MESSAGE,
    build_rag_components,
    format_citation_label,
    format_docs,
)
from retriever import SIMILARITY_THRESHOLD

# ── Page Config (must be the first Streamlit call) ───────────────────────────
st.set_page_config(
    page_title="Telecom Support Chat",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ────────────────────────────────────────────────────────────────
SAMPLE_CATEGORIES = {
    "📶 Connectivity & Speed": [
        "Why is my mobile internet so slow?",
        "My calls keep dropping — what should I do?",
        "How do I enable Wi-Fi calling?",
    ],
    "✈️ Roaming & Billing": [
        "How do I activate international roaming?",
        "Why is my bill higher than usual this month?",
        "I was charged for roaming but had a bundle active",
    ],
    "📱 SIM & Device": [
        "My phone shows SIM not detected after a restart",
        "How do I unlock my phone for another network?",
    ],
}

STARTER_PROMPTS = [
    ("🐢 Slow Mobile Data", "Why is my mobile internet so slow?"),
    ("✈️ International Roaming", "How do I activate international roaming?"),
    ("💳 Unexpected Bill Charge", "Why is my bill higher than usual this month?"),
    ("📵 SIM Not Detected", "My phone shows SIM not detected after a restart"),
]

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2rem;
        max-width: 960px;
    }
    .hero-card {
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        border: 1px solid rgba(128, 128, 128, 0.25);
        background: linear-gradient(135deg, rgba(37, 99, 235, 0.08), rgba(16, 185, 129, 0.06));
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
    }
    .hero-subtitle {
        opacity: 0.85;
        margin: 0;
        font-size: 0.96rem;
    }
    .kb-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.85rem;
    }
    .kb-badge {
        font-size: 0.78rem;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        border: 1px solid rgba(128, 128, 128, 0.3);
        background: rgba(255, 255, 255, 0.04);
    }
    .source-card {
        padding: 0.7rem 0.9rem;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.22);
        margin-bottom: 0.55rem;
        font-size: 0.88rem;
    }
    .source-meta {
        font-size: 0.78rem;
        opacity: 0.8;
        margin-bottom: 0.3rem;
    }
</style>
"""


# ── Configuration Helpers ────────────────────────────────────────────────────
def _read_secret(key: str, section: str | None = None) -> str:
    """Safely read a key from Streamlit secrets without raising if secrets.toml is absent."""
    try:
        if section is not None:
            if section in st.secrets and key in st.secrets[section]:
                return str(st.secrets[section][key]).strip()
            return ""
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        return ""
    return ""


def _configure_environment() -> str:
    """Load local .env / Streamlit secrets into os.environ and return GROQ_API_KEY."""
    load_dotenv()

    groq_api_key = _read_secret("GROQ_API_KEY") or os.environ.get("GROQ_API_KEY", "").strip()
    if groq_api_key:
        os.environ["GROQ_API_KEY"] = groq_api_key

    release_url = (
        os.environ.get("CHROMA_DB_RELEASE_URL", "").strip()
        or _read_secret("CHROMA_DB_RELEASE_URL")
        or _read_secret("chroma_store_url", section="github")
    )
    if release_url:
        os.environ["CHROMA_DB_RELEASE_URL"] = release_url

    return groq_api_key


@st.cache_resource(show_spinner=False)
def load_rag_pipeline(groq_api_key: str):
    """Initialize and cache the retriever and Groq LLM answer chain."""
    return build_rag_components(api_key=groq_api_key)


def _serialize_sources(docs: list) -> list[dict]:
    """Convert retrieved LangChain Document objects into session-safe dictionaries."""
    items = []
    for doc in docs:
        metadata = doc.metadata or {}
        items.append(
            {
                "label": format_citation_label(doc),
                "category": str(metadata.get("category", "general")),
                "score": metadata.get("score"),
                "content": doc.page_content.strip(),
            }
        )
    return items


def _render_sources(sources: list[dict], best_score: float | None, expanded: bool = False) -> None:
    """Display retrieved knowledge-base snippets and similarity distances in an expander."""
    if not sources:
        return

    score_text = f" · Best match distance: `{best_score:.3f}`" if best_score is not None else ""
    with st.expander(f"📚 Retrieved Sources ({len(sources)}){score_text}", expanded=expanded):
        for idx, src in enumerate(sources, start=1):
            dist_str = f"distance `{src['score']:.3f}`" if src.get("score") is not None else "n/a"
            safe_label = html.escape(src["label"])
            safe_category = html.escape(src["category"])
            safe_content = html.escape(src["content"]).replace("\n", "<br>")
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-meta">
                        <strong>#{idx} · {safe_label}</strong> · Category: <code>{safe_category}</code> · {dist_str}
                    </div>
                    <div>{safe_content}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _format_transcript(messages: list[dict]) -> str:
    """Format chat messages as a downloadable Markdown transcript."""
    lines = [
        "# Telecom Customer Care Chat Transcript",
        f"Exported: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]
    for msg in messages:
        role = "Customer" if msg["role"] == "user" else "Assistant"
        lines.append(f"## {role}")
        lines.append(msg["content"])
        if msg.get("sources"):
            labels = ", ".join(src["label"] for src in msg["sources"])
            lines.append(f"\n_Sources consulted: {labels}_")
        lines.append("")
    return "\n".join(lines)


def _init_session_state() -> None:
    """Ensure required Streamlit session_state keys exist."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


# ── App Entrypoint ───────────────────────────────────────────────────────────
def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_session_state()

    groq_api_key = _configure_environment()
    if not groq_api_key:
        st.error(
            "**Missing `GROQ_API_KEY`.** Add it to your Streamlit Cloud App Secrets (TOML) "
            "or a local `.env` file before running the app."
        )
        st.code(
            'GROQ_API_KEY = "gsk_your_key_here"\n'
            'CHROMA_DB_RELEASE_URL = "https://github.com/<owner>/<repo>/releases/download/<tag>/chroma-db.zip"',
            language="toml",
        )
        st.stop()

    try:
        with st.spinner("Loading knowledge base and embedding model…"):
            retriever, answer_chain = load_rag_pipeline(groq_api_key)
    except ChromaDatabaseError as exc:
        st.error(f"**Knowledge Base Error:** {exc}")
        st.info(
            "If deploying on Streamlit Cloud, add `CHROMA_DB_RELEASE_URL` (or `[github].chroma_store_url`) "
            "pointing to your public GitHub Release `chroma-db.zip` in **App Settings → Secrets**."
        )
        st.stop()
    except Exception as exc:
        st.error(f"**Startup Error:** Could not initialize the RAG pipeline ({exc}).")
        st.stop()

    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.title("📡 Telecom Support")
        st.caption("RAG Assistant · `openai/gpt-oss-120b` on Groq")
        st.success("Knowledge base ready (FAQ · Tickets · Guides)", icon="✅")

        st.divider()
        st.subheader("Quick Questions")
        selected_category = st.selectbox(
            "Browse by topic",
            options=list(SAMPLE_CATEGORIES.keys()),
            label_visibility="collapsed",
        )
        for sample_q in SAMPLE_CATEGORIES[selected_category]:
            if st.button(sample_q, use_container_width=True, key=f"sidebar_{sample_q}"):
                st.session_state.pending_question = sample_q
                st.rerun()

        st.divider()
        with st.expander("⚙️ Retrieval Settings", expanded=False):
            show_sources = st.toggle("Show retrieved sources", value=True)
            k_per_source = st.slider(
                "Matches per source (k)",
                min_value=1,
                max_value=5,
                value=3,
                help="Number of chunks retrieved from each collection (FAQ, Tickets, Guides).",
            )
            similarity_threshold = st.slider(
                "Confidence threshold (L2 distance)",
                min_value=0.50,
                max_value=1.80,
                value=float(SIMILARITY_THRESHOLD),
                step=0.05,
                help="Lower values require stricter similarity. Queries above this distance trigger fallback.",
            )

        st.divider()
        col_clear, col_export = st.columns(2)
        with col_clear:
            if st.button("🗑️ Clear", use_container_width=True, disabled=not st.session_state.messages):
                st.session_state.messages = []
                st.session_state.pending_question = None
                st.rerun()
        with col_export:
            st.download_button(
                "⬇️ Export",
                data=_format_transcript(st.session_state.messages),
                file_name="telecom_chat_transcript.md",
                mime="text/markdown",
                use_container_width=True,
                disabled=not st.session_state.messages,
            )

    # ── Header ───────────────────────────────────────────────────────────────
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">📡 Telecom Customer Care Assistant</div>
            <p class="hero-subtitle">
                Get instant, source-cited answers for mobile data, call drops, billing, SIM issues, and international roaming.
            </p>
            <div class="kb-badges">
                <span class="kb-badge">📘 FAQ Knowledge Base</span>
                <span class="kb-badge">🎫 Resolved Support Tickets</span>
                <span class="kb-badge">📄 Telecom User Guide</span>
                <span class="kb-badge">🛡️ Confidence Fallback (611)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Empty Welcome State ──────────────────────────────────────────────────
    if not st.session_state.messages:
        st.markdown("#### Try asking one of these common questions:")
        cols = st.columns(2)
        for idx, (label, starter_q) in enumerate(STARTER_PROMPTS):
            with cols[idx % 2]:
                if st.button(f"{label}\n\n{starter_q}", use_container_width=True, key=f"starter_{idx}"):
                    st.session_state.pending_question = starter_q
                    st.rerun()

    # ── Chat History ─────────────────────────────────────────────────────────
    for msg_idx, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("fallback"):
                    st.caption("Confidence threshold triggered — LLM skipped to avoid guessing.")
                elif show_sources and msg.get("sources"):
                    _render_sources(msg["sources"], msg.get("best_score"), expanded=False)
                if hasattr(st, "feedback"):
                    st.feedback("thumbs", key=f"feedback_{msg_idx}")

    # ── Input Resolution ─────────────────────────────────────────────────────
    question = st.chat_input("Describe your telecom issue (e.g., slow 4G, roaming charges, SIM error)…")
    if st.session_state.pending_question:
        question = st.session_state.pending_question
        st.session_state.pending_question = None

    # ── Handle New Question ──────────────────────────────────────────────────
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching support knowledge base…"):
                retrieval = retriever.invoke(
                    {
                        "query": question,
                        "k": k_per_source,
                        "threshold": similarity_threshold,
                    }
                )

            best_score = retrieval.get("best_score")
            if retrieval.get("fallback"):
                response_text = FALLBACK_MESSAGE
                st.warning(response_text, icon="📞")
                if best_score is not None:
                    st.caption(
                        f"Closest match distance was `{best_score:.3f}` "
                        f"(threshold: `{similarity_threshold:.2f}`). Skipped LLM generation."
                    )
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response_text,
                        "sources": [],
                        "best_score": best_score,
                        "fallback": True,
                    }
                )
            else:
                docs = retrieval["docs"]
                sources = _serialize_sources(docs)
                context_text = format_docs(docs)

                try:
                    response_text = st.write_stream(
                        answer_chain.stream({"context": context_text, "question": question})
                    )
                except Exception as exc:
                    response_text = (
                        "⚠️ Sorry, I encountered an error while generating a response from Groq. "
                        f"Please try again shortly.\n\n`{exc}`"
                    )
                    st.error(response_text)

                if show_sources:
                    _render_sources(sources, best_score, expanded=False)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response_text,
                        "sources": sources,
                        "best_score": best_score,
                        "fallback": False,
                    }
                )
                if hasattr(st, "feedback"):
                    st.feedback("thumbs", key=f"feedback_{len(st.session_state.messages) - 1}")


if __name__ == "__main__":
    main()
