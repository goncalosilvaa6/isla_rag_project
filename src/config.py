"""Configuração central (reprodutível): modelo de embeddings, chunking e caminhos."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
# Cache do texto extraído (inclui OCR dos PDFs digitalizados) -> evita repetir o OCR
PAGES_CACHE = BASE_DIR / "data" / "processed" / "pages.json"
CHROMA_PATH = str(BASE_DIR / "chromadb_storage")
COLLECTION_NAME = "isla_regulamentos"

# Modelo de embeddings multilingue (cobre português). Pode ser trocado por variável de ambiente,
# ex.: EMBEDDING_MODEL=intfloat/multilingual-e5-small
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
BASELINE_EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # modelo da Fase 2 (apenas para comparação)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))


def e5_prefix(model_name, kind):
    """Os modelos multilingual-e5 exigem os prefixos 'query: ' / 'passage: '."""
    if "e5" in model_name.lower():
        return "query: " if kind == "query" else "passage: "
    return ""
