import os
import chromadb
from chromadb.utils import embedding_functions
from ingest import RAW_DATA_DIR, extract_pages_from_pdfs, create_chunks

# Diretório onde o ChromaDB vai guardar os dados no teu disco
CHROMA_PATH = "chromadb_storage"
COLLECTION_NAME = "isla_regulamentos"

def build_vector_store():
    """Gera embeddings dos chunks e armazena-os no ChromaDB."""
    
    # 1. Obter os chunks de texto a partir do ingest.py
    print("--- 1. Carregar Chunks ---")
    pages = extract_pages_from_pdfs(RAW_DATA_DIR)
    chunks = create_chunks(pages, chunk_size=500, chunk_overlap=50)
    print(f"Prontos para indexar: {len(chunks)} chunks.\n")

    # 2. Configurar o Modelo de Embeddings (Gratuito e Local)
    print("--- 2. A carregar o Modelo de Embeddings (all-MiniLM-L6-v2) ---")
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    # 3. Inicializar a Base de Dados Vetorial ChromaDB
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    
    # Se a coleção já existir de testes anteriores, apaga para recriar limpa
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=sentence_transformer_ef
    )

    # 4. Preparar os dados para inserir no ChromaDB
    documents = []
    metadatas = []
    ids = []

    for idx, chunk in enumerate(chunks):
        documents.append(chunk["text"])
        metadatas.append({
            "documento": chunk["documento"],
            "pagina": chunk["pagina"]
        })
        ids.append(f"id_{idx}")

    # 5. Guardar tudo na base de dados
    print("--- 3. A Inserir os Vetores no ChromaDB ---")
    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    print(f"Sucesso! {collection.count()} vetores guardados na pasta '{CHROMA_PATH}'.\n")
    return collection

if __name__ == "__main__":
    build_vector_store()