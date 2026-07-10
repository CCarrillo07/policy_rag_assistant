import logging

from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import POLICIES_DIR, CHUNK_SIZE, CHUNK_OVERLAP

logger = logging.getLogger(__name__)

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
    
    logger.info("Loading policy documents from: %s", POLICIES_DIR)
    
    if not POLICIES_DIR.exists():
        logger.error("Policies folder not found: %s", POLICIES_DIR)
        raise FileNotFoundError(f"Policies folder not found: {POLICIES_DIR}")
    
    for file_path in POLICIES_DIR.iterdir():
        if file_path.name.startswith("."): 
            continue

        suffix = file_path.suffix.lower()
        
        try: 
            if suffix == ".pdf":
                loaded_docs = _load_pdf(file_path)
            elif suffix == ".txt":
                loaded_docs = _load_txt(file_path)
            elif suffix == ".docx":
                loaded_docs = _load_docx(file_path)
            else:
                logger.info("Skipping unsupported file: %s", file_path.name)
                continue
            
            for doc in loaded_docs:
                doc.metadata["source_file"] = file_path.name
                doc.metadata["source_path"] = str(file_path)
                
            documents.extend(loaded_docs)
            
            logger.info(
                "Loaded file: %s | Section/pages: %s",
                file_path.name,
                len(loaded_docs)
            )
        
        except Exception:
            logger.exception("Failed to load file: %s", file_path.name)
            raise
    
    logger.info("Finished loading policy documents. Total sections/pages: %s", len(documents))
    
    return documents

def split_documents(documents: List[Document]) -> List[Document]:
    
    logger.info("Splitting documents into chunks. Input documents: %s", len(documents))
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = CHUNK_SIZE,
        chunk_overlap = CHUNK_OVERLAP
    )
    
    chunks = text_splitter.split_documents(documents)
    
    logger.info("Document splitting completed. Chunks created: %s", len(chunks))
    
    return chunks