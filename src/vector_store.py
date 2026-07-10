import shutil
from typing import List

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from src.config import CHROMA_DIR, EMBEDDING_MODEL

def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=EMBEDDING_MODEL)

def reset_vector_store() -> None:
    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
        
def build_vector_store(chunks: List[Document]) -> Chroma:
    embeddings = get_embeddings()
    
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR)
    )
    
    return vector_store

def load_vector_store() -> Chroma:
    embeddings = get_embeddings()
    
    return Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings
    )