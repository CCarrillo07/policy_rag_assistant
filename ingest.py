from src.document_loader import load_policy_documents, split_documents
from src.vector_store import reset_vector_store, build_vector_store

def main() -> None:
    print("Loading policy documents...")
    documents = load_policy_documents()
    
    if not documents:
        print("No supported policy documents found.")
        print("Add PDF, TXT, or DOCX files to data/policies.")
        return
    
    print(f"Loaded {len(documents)} document section/pages.")
    
    print("Splitting documents into chunks...")
    chunks = split_documents(documents)
    
    print(f"Created {len(chunks)} chunks.")
    
    print("Resetting existing vector store...")
    reset_vector_store()
    
    print("Building new vector store...")
    build_vector_store(chunks)
    
    print("Ingestion completed succesfully.")
    
if __name__ == "__main__":
    main()