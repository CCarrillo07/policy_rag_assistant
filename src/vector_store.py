import logging

import shutil
from typing import List

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from src.config import CHROMA_DIR, EMBEDDING_MODEL

logger = logging.getLogger(__name__)

def get_embeddings() -> OllamaEmbeddings:
    logger.info("Initializing embedding model: %s", EMBEDDING_MODEL)
    return OllamaEmbeddings(model=EMBEDDING_MODEL)

def reset_vector_store() -> None:
    if CHROMA_DIR.exists():
        logger.info("Resetting vector store at: %s", CHROMA_DIR)
        shutil.rmtree(CHROMA_DIR)
    else:
        logger.info("No existing vector store found at: %s", CHROMA_DIR)
        
def build_vector_store(chunks: List[Document]) -> Chroma:
    logger.info("Building vector store. Chunks to index: %s", len(chunks))    
    
    embeddings = get_embeddings()
    
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR)
    )
    
    logger.info("Vector store built successfully at: %s", CHROMA_DIR)
    
    return vector_store

def load_vector_store() -> Chroma:
    logger.info("Loading vector store from: %s", CHROMA_DIR)
    
    embeddings = get_embeddings()
    
    vector_store = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings
    )
    
    logger.info("Vector store loaded successfully")
    
    return vector_store