"""Grelha de experiências de RECUPERAÇÃO (sem Groq): modelo x limpeza x chunk_size x overlap x top_k.

Usa um índice em memória (não altera chromadb_storage). Responde à QI 1 e produz a tabela antes/depois.
Uso: python src/experiments.py            -> escreve data/resultados_experiencias.csv
"""
import csv
import chromadb
from config import BASE_DIR, BASELINE_EMBEDDING_MODEL, EMBEDDING_MODEL
from embeddings import encode
from ingest import extract_pages_from_pdfs, create_chunks

BENCH = BASE_DIR / "data" / "benchmark_testes.csv"
OUT = BASE_DIR / "data" / "resultados_experiencias.csv"

# (nome, modelo, limpar_cabeçalhos, chunk_size, overlap)  -> a 1.ª linha reproduz a Fase 2
CONFIGS = [("Fase 2 (baseline)", BASELINE_EMBEDDING_MODEL, False, 500, 50)]
for chunk, ov in [(500, 50), (800, 100), (1000, 150), (1000, 100), (1200, 150)]:
    CONFIGS.append((f"multilingue + limpeza {chunk}/{ov}", EMBEDDING_MODEL, True, chunk, ov))
CONFIGS.insert(1, ("só limpeza (embedding antigo) 500/50", BASELINE_EMBEDDING_MODEL, True, 500, 50))
TOP_KS = [3, 5]


def positivas():
    with open(BENCH, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f, delimiter=";") if r["tipo"].strip().lower() == "positiva"]


def avaliar(model, limpar, chunk, ov, qs):
    chunks = create_chunks(extract_pages_from_pdfs(clean_headers=limpar), chunk, ov)
    col = chromadb.EphemeralClient().create_collection(f"exp_{abs(hash((model, limpar, chunk, ov)))}", metadata={"hnsw:space": "cosine"})
    col.add(embeddings=encode([c["text"] for c in chunks], model, "passage"),
            documents=[c["text"] for c in chunks],
            metadatas=[{"documento": c["documento"], "pagina": c["pagina"]} for c in chunks],
            ids=[str(i) for i in range(len(chunks))])
    res = col.query(query_embeddings=encode([q["pergunta"] for q in qs], model, "query"), n_results=max(TOP_KS))
    linhas = []
    for k in TOP_KS:
        hd = hp = 0
        for q, metas in zip(qs, res["metadatas"]):
            top = metas[:k]
            hd += any(m["documento"] == q["doc_esperado"].strip() for m in top)
            hp += any(m["documento"] == q["doc_esperado"].strip() and str(m["pagina"]) == q["pagina_esperada"].strip() for m in top)
        linhas.append((k, hd, hp, len(qs)))
    return len(chunks), linhas


if __name__ == "__main__":
    qs = positivas()
    rows = []
    for nome, model, limpar, chunk, ov in CONFIGS:
        n, linhas = avaliar(model, limpar, chunk, ov, qs)
        for k, hd, hp, tot in linhas:
            rows.append({"config": nome, "modelo": model, "limpeza": limpar, "chunk_size": chunk, "overlap": ov,
                         "n_chunks": n, "top_k": k, "hit_doc": f"{hd}/{tot}", "hit_doc_%": round(100 * hd / tot, 1),
                         "hit_pag": f"{hp}/{tot}", "hit_pag_%": round(100 * hp / tot, 1)})
            print(f"{nome:45s} k={k} chunks={n:3d}  doc {hd}/{tot}  pág {hp}/{tot}")
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        w.writeheader(); w.writerows(rows)
    print(f"\nGuardado em {OUT}")
