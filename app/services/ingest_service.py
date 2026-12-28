from pathlib import Path
from typing import Dict, Any, List
from app.services.rag_service import get_embeddings, invalidate_faiss_cache

def load_and_split_file(file_path: str, chunk_size: int = 500, chunk_overlap: int = 50) -> List[Any]:
    """Load a supported document (.txt, .pdf, .docx) and split it into text chunks."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File '{file_path}' does not exist.")

    suffix = path.suffix.lower()

    from langchain_community.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader
    if suffix == ".txt":
        loader = TextLoader(str(path), encoding="utf-8")
    elif suffix == ".pdf":
        loader = PyPDFLoader(str(path))
    elif suffix == ".docx":
        loader = Docx2txtLoader(str(path))
    else:
        raise ValueError(f"Unsupported file format '{suffix}'. Supported formats are: .pdf, .docx, .txt")

    documents = loader.load()

    from langchain_text_splitters import RecursiveCharacterTextSplitter
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return text_splitter.split_documents(documents)

def ingest_file_to_faiss(
    file_path: str,
    index_path: str = "faiss_index",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> Dict[str, Any]:
    """Load, chunk, embed, and persist a document into a local FAISS index."""
    path = Path(file_path)
    chunks = load_and_split_file(file_path=file_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    
    if not chunks:
        return {
            "filename": path.name,
            "chunks_added": 0,
            "message": "No text content found to index."
        }

    embeddings = get_embeddings()
    index_dir = Path(index_path)
    
    from langchain_community.vectorstores import FAISS
    if index_dir.exists() and (index_dir / "index.faiss").exists():
        db = FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)
        db.add_documents(chunks)
    else:
        db = FAISS.from_documents(chunks, embeddings)
        
    db.save_local(str(index_dir))
    invalidate_faiss_cache(str(index_dir))
    
    return {
        "filename": path.name,
        "chunks_added": len(chunks),
        "index_path": str(index_dir.resolve())
    }
