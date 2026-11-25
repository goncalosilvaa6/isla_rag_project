import csv
import time
from pathlib import Path
from sentence_transformers import SentenceTransformer, util
from retriever import search_relevant_chunks
from generator import generate_answer_from_chunks

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CSV = BASE_DIR / "data" / "benchmark_testes.csv"
OUTPUT_CSV = BASE_DIR / "data" / "resultados_teste.csv"

FRASE_RECUSA = "não encontro essa informação nos regulamentos disponibilizados"

def executar_benchmark(caminho_csv=DEFAULT_CSV, top_k=3, temperatura=0.1):
    # Modelo local para medir similaridade semântica entre resposta gerada e esperada
    eval_model = SentenceTransformer("all-MiniLM-L6-v2")

    resultados = []
    hits_doc = 0
    hits_pagina = 0
    total_positivas = 0
    recusas_corretas = 0
    total_negativas = 0
    similaridades_positivas = []

    with open(caminho_csv, mode="r", encoding="utf-8") as f:
        leitor = csv.DictReader(f, delimiter=";")

        for linha in leitor:
            pergunta = linha["pergunta"].strip()
            doc_esp = linha["doc_esperado"].strip()
            pag_esp = str(linha["pagina_esperada"]).strip()
            resp_esp = linha["resposta_esperada"].strip()
            tipo = linha["tipo"].strip().lower()

            inicio = time.perf_counter()
            chunks = search_relevant_chunks(pergunta, top_k=top_k)
            resposta_gerada = generate_answer_from_chunks(pergunta, chunks, temperatura=temperatura)
            latencia = round(time.perf_counter() - inicio, 2)

            acertou_doc = "N/A"
            acertou_pag = "N/A"
            acertou_recusa = "N/A"
            sim_semantica = "N/A"
            citou_fonte = doc_esp.lower() in resposta_gerada.lower() if tipo == "positiva" else "N/A"

            if tipo == "positiva":
                total_positivas += 1
                docs_rec = [c["documento"] for c in chunks]
                acertou_doc = doc_esp in docs_rec
                acertou_pag = any(
                    c["documento"] == doc_esp and str(c["pagina"]) == pag_esp
                    for c in chunks
                )
                if acertou_doc:
                    hits_doc += 1
                if acertou_pag:
                    hits_pagina += 1

                # Similaridade semântica (métrica de Geração)
                emb1 = eval_model.encode(resposta_gerada, convert_to_tensor=True)
                emb2 = eval_model.encode(resp_esp, convert_to_tensor=True)
                score = round(float(util.cos_sim(emb1, emb2).item()), 3)
                sim_semantica = score
                similaridades_positivas.append(score)

            elif tipo == "negativa":
                total_negativas += 1
                # Controlo de alucinação (métrica de Factualidade/Guardrail)
                acertou_recusa = FRASE_RECUSA in resposta_gerada.lower()
                if acertou_recusa:
                    recusas_corretas += 1

            resultados.append({
                "id": linha["id"],
                "tipo": tipo,
                "pergunta": pergunta,
                "acertou_doc": acertou_doc,
                "acertou_pag": acertou_pag,
                "citou_fonte": citou_fonte,
                "sim_semantica": sim_semantica,
                "acertou_recusa": acertou_recusa,
                "latencia_s": latencia,
                "resposta_esperada": resp_esp,
                "resposta_gerada": resposta_gerada.replace("\n", " ")
            })

            time.sleep(3)

    with open(OUTPUT_CSV, mode="w", encoding="utf-8", newline="") as out:
        campos = [
            "id", "tipo", "pergunta", "acertou_doc", "acertou_pag",
            "citou_fonte", "sim_semantica", "acertou_recusa",
            "latencia_s", "resposta_esperada", "resposta_gerada"
        ]
        writer = csv.DictWriter(out, fieldnames=campos, delimiter=";")
        writer.writeheader()
        writer.writerows(resultados)

    hit_rate_doc = (hits_doc / total_positivas) * 100 if total_positivas else 0
    hit_rate_pag = (hits_pagina / total_positivas) * 100 if total_positivas else 0
    taxa_recusa = (recusas_corretas / total_negativas) * 100 if total_negativas else 0
    sim_media = round(sum(similaridades_positivas) / len(similaridades_positivas), 3) if similaridades_positivas else 0
    latencia_media = round(sum(r["latencia_s"] for r in resultados) / len(resultados), 2) if resultados else 0

    print(f"\n=== RESUMO DA AVALIAÇÃO ({len(resultados)} testes | top_k={top_k} | T={temperatura}) ===")
    print(f"[Recuperação] Hit Rate Documento     : {hit_rate_doc:.1f}% ({hits_doc}/{total_positivas})")
    print(f"[Recuperação] Hit Rate Página Exata  : {hit_rate_pag:.1f}% ({hits_pagina}/{total_positivas})")
    print(f"[Geração]     Similaridade Semântica : {sim_media:.3f} (0 a 1)")
    print(f"[Factualidade] Controlo Alucinações  : {taxa_recusa:.1f}% ({recusas_corretas}/{total_negativas} recusas corretas)")
    print(f"[Desempenho]  Latência Média         : {latencia_media}s")
    print(f"Resultados detalhados guardados em   : {OUTPUT_CSV}\n")

if __name__ == "__main__":
    executar_benchmark(top_k=5, temperatura=0.1)