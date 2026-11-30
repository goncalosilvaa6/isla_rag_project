import argparse
import chromadb
from config import CHROMA_PATH, COLLECTION_NAME, EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP
from embeddings import encode
from ingest import extract_pages_from_pdfs, create_chunks


def build_vector_store(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, model_name=EMBEDDING_MODEL):
    """Gera embeddings dos chunks e guarda-os no ChromaDB com distância cosseno."""
    print("--- 1. Extração, limpeza e chunking ---")
    pages = extract_pages_from_pdfs()
    chunks = create_chunks(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    print(f"{len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap}).")

    print(f"--- 2. Embeddings ({model_name}) ---")
    vectors = encode([c["text"] for c in chunks], model_name, kind="passage")

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    # O modelo fica nos metadados da coleção para o retriever usar o mesmo (evita incoerências)
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "embedding_model": model_name},
    )
    collection.add(
        embeddings=vectors,
        documents=[c["text"] for c in chunks],
        metadatas=[{"documento": c["documento"], "pagina": c["pagina"]} for c in chunks],
        ids=[f"id_{i}" for i in range(len(chunks))],
    )
    print(f"--- 3. {collection.count()} vetores guardados em '{CHROMA_PATH}' ---")
    return collection


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    ap.add_argument("--overlap", type=int, default=CHUNK_OVERLAP)
    ap.add_argument("--model", default=EMBEDDING_MODEL)
    a = ap.parse_args()
    build_vector_store(a.chunk_size, a.overlap, a.model)
