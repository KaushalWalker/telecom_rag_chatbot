"""
Builds the RAG pipeline:
  merged retriever -> prompt -> openai/gpt-oss-120b on Groq -> string output
"""
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq

from retriever import build_retriever

FALLBACK_MESSAGE = (
    "I don't have enough information in our support knowledge base to answer that confidently. "
    "Please call **611** or reach out via the **MyTelecom** app for direct assistance."
)

SYSTEM_PROMPT = """You are a helpful and professional telecom customer care assistant.
Your job is to help customers resolve technical and billing issues with their mobile service.

Use ONLY the context below to answer the customer's question.

Every piece of information in your answer must include its source citation using the exact tag shown in the context header.

Examples:
- You can activate your SIM through the app. (Source: FAQ-12)
- Restart your phone and re-seat the SIM card. (Source: Ticket-TK-001)
- Check APN settings under Mobile Network. (Source: Guide p.3)

If multiple sources support an answer, mention all relevant citations.
Do not invent citations. Use only the citations provided in the context.

The context comes from three sources:
- FAQ entries (general policy and how-to information)
- Past support tickets (real resolved cases with step-by-step resolutions)
- Telecom user guides (technical manuals and step-by-step troubleshooting)

If the context does not contain enough information to answer confidently, say so clearly \
and suggest the customer call 611 or use the MyTelecom app.

Context:
{context}
"""


def format_citation_label(doc: Document) -> str:
    """Return a consistent, human-readable citation label for a retrieved Document."""
    metadata = doc.metadata or {}
    source = str(metadata.get("source") or metadata.get("source_type") or "unknown").lower()

    if source == "faq":
        faq_id = metadata.get("faq_id")
        return f"FAQ-{faq_id}" if faq_id is not None else "FAQ"
    if source == "ticket":
        ticket_id = metadata.get("ticket_id")
        return f"Ticket-{ticket_id}" if ticket_id else "Ticket"
    if source == "guide":
        page = metadata.get("page_label") or metadata.get("page")
        if page is not None:
            return f"Guide p.{page}"
        chunk_idx = metadata.get("chunk_index")
        return f"Guide #{chunk_idx}" if chunk_idx is not None else "Guide"

    return source.upper()


def format_docs(docs_or_result: list[Document] | dict) -> str:
    """Format retrieved documents with citation headers for the LLM prompt."""
    docs = docs_or_result["docs"] if isinstance(docs_or_result, dict) else docs_or_result
    sections = []

    for doc in docs:
        label = format_citation_label(doc)
        sections.append(f"[{label}]\n{doc.page_content}")

    return "\n\n---\n\n".join(sections)


def _create_llm(api_key: str | None = None) -> ChatGroq:
    """Instantiate the Groq chat model."""
    kwargs = {
        "model": "openai/gpt-oss-120b",
        "temperature": 0,
        "max_tokens": None,
        "reasoning_format": "parsed",
        "timeout": None,
        "max_retries": 2,
    }
    if api_key:
        kwargs["api_key"] = api_key
    return ChatGroq(**kwargs)


def build_answer_chain(api_key: str | None = None):
    """Create the prompt -> LLM -> string chain expecting {'context', 'question'}."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    llm = _create_llm(api_key=api_key)
    return prompt | llm | StrOutputParser()


def build_rag_components(api_key: str | None = None):
    """Return (retriever, answer_chain) so callers can inspect fallback & citations."""
    retriever = build_retriever()
    answer_chain = build_answer_chain(api_key=api_key)
    return retriever, answer_chain


def build_chain(api_key: str | None = None):
    """Build an end-to-end runnable chain (question -> answer string)."""
    retriever, answer_chain = build_rag_components(api_key=api_key)
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | answer_chain
    )
