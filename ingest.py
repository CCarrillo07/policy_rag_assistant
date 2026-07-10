import logging
from src.logger_config import setup_logging

from src.document_loader import load_policy_documents, split_documents
from src.vector_store import reset_vector_store, build_vector_store

logger = logging.getLogger(__name__)

def main() -> None:
    setup_logging()
    
    logger.info("Starting policy document ingestion")
    documents = load_policy_documents()
    
    if not documents:
        logger.warning("No supported policy documents found")
        logger.warning("Add PDF, TXT, or DOCX files to data/policies")
        return
    
    logger.info("Loaded %s document section/pages", len(documents))
    
    logger.info("Splitting documents into chunks")
    chunks = split_documents(documents)
    
    logger.info("Created %s chunks", len(chunks))
    
    logger.info("Resetting existing vector store")
    reset_vector_store()
    
    logger.info("Building new vector store")
    build_vector_store(chunks)
    
    logger.info("Ingestion completed successfully")
    
if __name__ == "__main__":
    main()