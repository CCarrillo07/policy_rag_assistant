from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import POLICIES_DIR, CHUNK_SIZE, CHUNK_OVERLAP

def _load_pdf(file_path: Path) -> List[Document]:
    loader = PyPDFLoader(file_path)
    return loader.load()

def _load_txt(file_path: Path) -> List[Document]:
    loader = TextLoader(str(file_path), encoding="utf-8")
    return loader.load()


def _load_docx(file_path: Path) -> List[Document]:
    loader = Docx2txtLoader(str(file_path))
    return loader.load()

def load_policy_documents() -> List[Document]:
    documents: List[Document] = []
    
    if not POLICIES_DIR.exists():
        raise FileNotFoundError(f"Policies folder not found: {POLICIES_DIR}")
    
    for file_path in POLICIES_DIR.iterdir():
        if file_path.name.startswith("."): 
            continue

        suffix = file_path.suffix.lower()
        
        if suffix == ".pdf":
            loaded_docs = _load_pdf(file_path)
        elif suffix == ".txt":
            loaded_docs = _load_txt(file_path)
        elif suffix == ".docx":
            loaded_docs = _load_docx(file_path)
        else:
            continue
        
        for doc in loaded_docs:
            doc.metadata["source_file"] = file_path.name
            doc.metadata["source_path"] = str(file_path)
            
        documents.extend(loaded_docs)
    
    return documents

def split_documents(documents: List[Document]) -> List[Document]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = CHUNK_SIZE,
        chunk_overlap = CHUNK_OVERLAP
    )
    
    return text_splitter.split_documents(documents)