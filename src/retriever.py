import chromadb
from config import CHROMA_PATH, COLLECTION_NAME
from embeddings import encode

_COLLECTION = None


def get_vector_collection():
    """Carrega a coleção ChromaDB uma só vez."""
    global _COLLECTION
    if _COLLECTION is None:
        _COLLECTION = chromadb.PersistentClient(path=CHROMA_PATH).get_collection(name=COLLECTION_NAME)
    return _COLLECTION


def search_relevant_chunks(query, top_k=3):
    """Devolve os top_k chunks mais semelhantes (usa o mesmo modelo com que o índice foi criado)."""
    collection = get_vector_collection()
    model_name = (collection.metadata or {}).get("embedding_model")
    if model_name is None:
        raise RuntimeError("Índice sem 'embedding_model'. Reconstrói-o com: python src/vectorstore.py")
    results = collection.query(query_embeddings=encode([query], model_name, kind="query"), n_results=top_k)

    return [
        {"text": doc, "documento": meta["documento"], "pagina": meta["pagina"], "distancia": dist}
        for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0])
    ]


if __name__ == "__main__":
    q = "Qual é o endereço de e-mail para contactar a Comissão de Ética do ISLA?"
    for i, c in enumerate(search_relevant_chunks(q, top_k=3), start=1):
        print(f"#{i} | Distância: {c['distancia']:.4f} | {c['documento']} (Pág. {c['pagina']})")
        print(f"Excerto: {c['text'][:180]}...\n")
