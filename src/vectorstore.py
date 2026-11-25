from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
from ingest import extract_pages_from_pdfs, create_chunks

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
CHROMA_PATH = str(BASE_DIR / "chromadb_storage")
COLLECTION_NAME = "isla_regulamentos"

def build_vector_store(chunk_size=500, chunk_overlap=50):
    """Gera embeddings dos chunks e armazena-os no ChromaDB com distância cossenual."""
    print("--- 1. Carregar Chunks ---")
    pages = extract_pages_from_pdfs(str(RAW_DATA_DIR))
    chunks = create_chunks(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    print(f"Prontos para indexar: {len(chunks)} chunks.\n")

    print("--- 2. A carregar o Modelo de Embeddings (all-MiniLM-L6-v2) ---")
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    # hnsw:space = cosine alinha o código com a teoria do relatório (distância cossenual)
    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=sentence_transformer_ef,
        metadata={"hnsw:space": "cosine"}
    )

    documents = [c["text"] for c in chunks]
    metadatas = [{"documento": c["documento"], "pagina": c["pagina"]} for c in chunks]
    ids = [f"id_{idx}" for idx in range(len(chunks))]

    print("--- 3. A Inserir os Vetores no ChromaDB ---")
    collection.add(documents=documents, metadatas=metadatas, ids=ids)
    print(f"Sucesso! {collection.count()} vetores guardados em '{CHROMA_PATH}'.\n")
    return collection

if __name__ == "__main__":
    build_vector_store()