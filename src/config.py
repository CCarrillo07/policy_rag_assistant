from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

POLICIES_DIR = BASE_DIR / "data" / "policies"
CHROMA_DIR = BASE_DIR / "storage" / "chroma"

CHAT_MODEL = "llama3.1:latest"
EMBEDDING_MODEL = "nomic-embed-text:latest"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RETRIEVAL_K = 5