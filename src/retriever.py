import os
import chromadb
from chromadb.utils import embedding_functions

CHROMA_PATH = "chromadb_storage"
COLLECTION_NAME = "isla_regulamentos"

def get_vector_collection():
    """Conecta à base de dados vetorial do ChromaDB existente."""
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    
    return client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=sentence_transformer_ef
    )

def search_relevant_chunks(query, top_k=3):
    """Procura os top_k chunks mais semelhantes à pergunta do utilizador."""
    collection = get_vector_collection()
    
    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )
    
    retrieved_chunks = []
    
    documents = results['documents'][0]
    metadatas = results['metadatas'][0]
    distances = results['distances'][0]
    
    for doc, meta, dist in zip(documents, metadatas, distances):
        retrieved_chunks.append({
            "text": doc,
            "documento": meta["documento"],
            "pagina": meta["pagina"],
            "distancia": dist
        })
        
    return retrieved_chunks

if __name__ == "__main__":
    # Teste prático com uma pergunta real do benchmark
    test_query = "Qual é o endereço de e-mail para contactar a Comissão de Ética do ISLA?"
    print(f"--- Pergunta de Teste: '{test_query}' ---\n")
    
    chunks = search_relevant_chunks(test_query, top_k=3)
    
    for idx, chunk in enumerate(chunks, start=1):
        print(f"Resultado #{idx} (Distância semântica: {chunk['distancia']:.4f})")
        print(f"Documento : {chunk['documento']}")
        print(f"Página    : {chunk['pagina']}")
        print(f"Excerto   :\n\"{chunk['text']}\"\n")
        print("-" * 60)