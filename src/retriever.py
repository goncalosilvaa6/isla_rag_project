from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_PATH = str(BASE_DIR / "chromadb_storage")
COLLECTION_NAME = "isla_regulamentos"

_COLLECTION = None

def get_vector_collection():
    """Carrega o modelo de embeddings e a coleção ChromaDB apenas uma vez."""
    global _COLLECTION
    if _COLLECTION is None:
        sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _COLLECTION = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=sentence_transformer_ef
        )
    return _COLLECTION

def search_relevant_chunks(query, top_k=3):
    """Procura os top_k chunks mais semelhantes à pergunta do utilizador."""
    collection = get_vector_collection()
    results = collection.query(query_texts=[query], n_results=top_k)

    retrieved_chunks = []
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        retrieved_chunks.append({
            "text": doc,
            "documento": meta["documento"],
            "pagina": meta["pagina"],
            "distancia": dist
        })
    return retrieved_chunks

if __name__ == "__main__":
    test_query = "Qual é o endereço de e-mail para contactar a Comissão de Ética do ISLA?"
    chunks = search_relevant_chunks(test_query, top_k=3)
    for idx, chunk in enumerate(chunks, start=1):
        print(f"#{idx} | Distância: {chunk['distancia']:.4f} | {chunk['documento']} (Pág. {chunk['pagina']})")
        print(f"Excerto: {chunk['text'][:180]}...\n")