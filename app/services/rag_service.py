import os
import threading
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from app.core.config import settings

_CACHE_LOCK = threading.Lock()
_EMBEDDINGS_CACHE: Dict[Tuple[str, str], Any] = {}
_LLM_CACHE: Dict[Tuple[str, str], Any] = {}
_FAISS_CACHE: Dict[str, Tuple[int, Any]] = {}


def clear_rag_caches() -> None:
    """Clear cached embedding/LLM clients and in-memory FAISS indices."""
    with _CACHE_LOCK:
        _EMBEDDINGS_CACHE.clear()
        _LLM_CACHE.clear()
        _FAISS_CACHE.clear()


def invalidate_faiss_cache(index_path: str = "faiss_index") -> None:
    """Invalidate the cached FAISS index entry for a given directory path."""
    resolved = str(Path(index_path).resolve())
    with _CACHE_LOCK:
        _FAISS_CACHE.pop(resolved, None)


def get_embeddings():
    gemini_key = settings.GEMINI_API_KEY
    openai_key = settings.OPENAI_API_KEY
    cache_key = (gemini_key, openai_key)

    with _CACHE_LOCK:
        if cache_key in _EMBEDDINGS_CACHE:
            return _EMBEDDINGS_CACHE[cache_key]

    instance = None
    if gemini_key:
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            instance = GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-001",
                google_api_key=gemini_key
            )
        except Exception as e:
            print(f"Error initializing Gemini embeddings: {e}")

    if instance is None and openai_key:
        try:
            from langchain_openai import OpenAIEmbeddings
            instance = OpenAIEmbeddings(
                api_key=openai_key
            )
        except Exception as e:
            print(f"Error initializing OpenAI embeddings: {e}")

    if instance is None:
        raise ValueError("No valid embedding provider available. Please configure GEMINI_API_KEY or OPENAI_API_KEY.")

    with _CACHE_LOCK:
        _EMBEDDINGS_CACHE[cache_key] = instance
    return instance


def get_llm():
    gemini_key = settings.GEMINI_API_KEY
    openai_key = settings.OPENAI_API_KEY
    cache_key = (gemini_key, openai_key)

    with _CACHE_LOCK:
        if cache_key in _LLM_CACHE:
            return _LLM_CACHE[cache_key]

    instance = None
    if gemini_key:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            instance = ChatGoogleGenerativeAI(
                model="gemini-3.1-flash-lite",
                google_api_key=gemini_key,
                temperature=0.7,
                timeout=30.0,
                max_retries=2,
            )
        except Exception as e:
            print(f"Error initializing Gemini LLM: {e}")

    if instance is None and openai_key:
        try:
            from langchain_openai import ChatOpenAI
            instance = ChatOpenAI(
                model="gpt-4o-mini",
                api_key=openai_key,
                temperature=0.7
            )
        except Exception as e:
            print(f"Error initializing OpenAI LLM: {e}")

    if instance is None:
        raise ValueError("No valid LLM provider available. Please configure GEMINI_API_KEY or OPENAI_API_KEY.")

    with _CACHE_LOCK:
        _LLM_CACHE[cache_key] = instance
    return instance


def get_cached_faiss_index(index_path: str, embeddings: Any) -> Any:
    """Load FAISS index with mtime-checked in-memory caching to avoid per-request disk reads."""
    path = Path(index_path)
    resolved = str(path.resolve())
    index_file = path / "index.faiss"
    mtime_ns = index_file.stat().st_mtime_ns if index_file.exists() else 0

    with _CACHE_LOCK:
        cached = _FAISS_CACHE.get(resolved)
        if cached is not None and cached[0] == mtime_ns:
            return cached[1]

    from langchain_community.vectorstores import FAISS
    db = FAISS.load_local(str(path), embeddings, allow_dangerous_deserialization=True)
    with _CACHE_LOCK:
        _FAISS_CACHE[resolved] = (mtime_ns, db)
    return db


def _extract_text_content(content: Any) -> str:
    """Normalize string or multipart list responses from LangChain chat models."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and "text" in part:
                parts.append(str(part["text"]))
        return "".join(parts)
    return str(content) if content is not None else ""

from app.services.memory import memory_manager


def retrieve_with_timings(
    query: str,
    db: Any,
    embeddings: Any,
    k: int = 4,
    query_vector: Optional[List[float]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """Embed query (unless precomputed) and run FAISS top-k search with stage timings in ms."""
    if query_vector is None:
        embed_t0 = time.perf_counter()
        query_vector = embeddings.embed_query(query)
        embed_ms = (time.perf_counter() - embed_t0) * 1000.0
    else:
        embed_ms = 0.0

    faiss_t0 = time.perf_counter()
    results = db.similarity_search_with_score_by_vector(query_vector, k=k)
    faiss_search_ms = (time.perf_counter() - faiss_t0) * 1000.0

    sources: List[Dict[str, Any]] = []
    for doc, score in results:
        sources.append({
            "source": doc.metadata.get("source", "Unknown"),
            "content": doc.page_content.strip(),
            "score": round(float(score), 4)
        })

    timings = {
        "embed_ms": round(embed_ms, 3),
        "faiss_search_ms": round(faiss_search_ms, 3),
        "retrieval_ms": round(embed_ms + faiss_search_ms, 3),
    }
    return sources, timings


def query_rag_pipeline(
    query: str,
    session_id: str = None,
    index_path: str = "faiss_index",
    k: int = 4,
    embeddings: Any = None,
    db: Any = None,
    llm: Any = None,
    query_vector: Optional[List[float]] = None,
    measure_ttft: bool = False,
) -> Dict[str, Any]:
    """Run retrieval + LLM generation with per-stage latency measurements in milliseconds."""
    total_t0 = time.perf_counter()

    index_load_t0 = time.perf_counter()
    if db is None:
        path = Path(index_path)
        if not path.exists():
            return {
                "answer": f"Vector index directory '{index_path}' not found. Please ingest documents first.",
                "sources": []
            }
        if embeddings is None:
            embeddings = get_embeddings()
        db = get_cached_faiss_index(str(path), embeddings)
    elif embeddings is None:
        embeddings = get_embeddings()
    index_load_ms = (time.perf_counter() - index_load_t0) * 1000.0

    sources, retrieval_timings = retrieve_with_timings(
        query=query,
        db=db,
        embeddings=embeddings,
        k=k,
        query_vector=query_vector,
    )

    context = "\n\n".join([f"[Source: {s['source']}]\n{s['content']}" for s in sources])

    chat_history = memory_manager.get_history_string(session_id) if session_id else ""

    from langchain_core.prompts import PromptTemplate

    template = """You are a helpful assistant. Answer the user's question using the conversation history and provided context. If the answer cannot be determined, say "I don't know based on the provided documents."

Conversation History:
{chat_history}

Context:
{context}

Question: {question}

Answer:"""

    prompt = PromptTemplate(template=template, input_variables=["chat_history", "context", "question"])
    if llm is None:
        llm = get_llm()

    chain = prompt | llm
    invoke_payload = {
        "chat_history": chat_history,
        "context": context,
        "question": query
    }

    ttft_ms: Optional[float] = None
    llm_t0 = time.perf_counter()
    if measure_ttft:
        text_chunks: List[str] = []
        for chunk in chain.stream(invoke_payload):
            piece = _extract_text_content(getattr(chunk, "content", chunk))
            if piece and ttft_ms is None:
                ttft_ms = (time.perf_counter() - llm_t0) * 1000.0
            if piece:
                text_chunks.append(piece)
        answer_str = "".join(text_chunks).strip()
        if ttft_ms is None:
            ttft_ms = (time.perf_counter() - llm_t0) * 1000.0
    else:
        response = chain.invoke(invoke_payload)
        raw_content = response.content if hasattr(response, "content") else response
        answer_str = _extract_text_content(raw_content).strip()
    llm_ms = (time.perf_counter() - llm_t0) * 1000.0

    if session_id:
        memory_manager.add_interaction(session_id=session_id, question=query, answer=answer_str)

    total_ms = (time.perf_counter() - total_t0) * 1000.0

    timings_ms: Dict[str, Any] = {
        "index_load_ms": round(index_load_ms, 3),
        **retrieval_timings,
        "llm_ms": round(llm_ms, 3),
        "total_ms": round(total_ms, 3),
    }
    if ttft_ms is not None:
        timings_ms["ttft_ms"] = round(ttft_ms, 3)

    return {
        "answer": answer_str,
        "sources": sources,
        "timings_ms": timings_ms,
    }

