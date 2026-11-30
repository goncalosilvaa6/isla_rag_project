"""Codificação de textos com sentence-transformers (partilhada por indexação, pesquisa e experiências)."""
from sentence_transformers import SentenceTransformer
from config import e5_prefix

_MODELS = {}


def get_model(model_name):
    if model_name not in _MODELS:
        _MODELS[model_name] = SentenceTransformer(model_name)
    return _MODELS[model_name]


def encode(texts, model_name, kind="passage"):
    """kind='passage' para chunks, 'query' para perguntas (relevante nos modelos e5)."""
    prefix = e5_prefix(model_name, kind)
    vecs = get_model(model_name).encode([prefix + t for t in texts], normalize_embeddings=True, show_progress_bar=False)
    return vecs.tolist()
