import os
import time
from pathlib import Path
import requests
from dotenv import load_dotenv
from retriever import search_relevant_chunks

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
_CACHED_MODEL = None

def get_best_groq_model(api_key):
    """Obtém e guarda em cache o modelo de texto ativo na Groq."""
    global _CACHED_MODEL
    if _CACHED_MODEL is not None:
        return _CACHED_MODEL

    url = "https://api.groq.com/openai/v1/models"
    headers = {"Authorization": f"Bearer {api_key.strip()}"}

    response = requests.get(url, headers=headers, timeout=15)
    if response.status_code != 200:
        raise RuntimeError(f"Erro de autenticação Groq (HTTP {response.status_code}): {response.text}")

    model_ids = [m["id"] for m in response.json().get("data", [])]
    preferred_models = [
        "openai/gpt-oss-120b",
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "openai/gpt-oss-20b"
    ]

    for model in preferred_models:
        if model in model_ids:
            _CACHED_MODEL = model
            return _CACHED_MODEL

    for m_id in model_ids:
        if not any(x in m_id.lower() for x in ["whisper", "guard", "orpheus"]):
            _CACHED_MODEL = m_id
            return _CACHED_MODEL

    raise RuntimeError("Nenhum modelo de texto disponível na conta Groq.")

def generate_answer_from_chunks(query, chunks, temperatura=0.1):
    """Gera a resposta via Groq API a partir de chunks já recuperados, com retry para HTTP 429."""
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY não encontrada. Cria o ficheiro .env na raiz do projeto.")

    if not chunks:
        return "Não encontro essa informação nos regulamentos disponibilizados."

    model_name = get_best_groq_model(GROQ_API_KEY)

    context_text = ""
    for idx, chunk in enumerate(chunks, start=1):
        context_text += (
            f"\n--- FONTE [{idx}] ---\n"
            f"Documento: {chunk['documento']}\n"
            f"Página: {chunk['pagina']}\n"
            f"Texto: {chunk['text']}\n"
        )

    system_instruction = (
        "És um assistente académico oficial do ISLA - Gaia. "
        "Responde à pergunta do utilizador utilizando EXCLUSIVAMENTE o contexto fornecido.\n\n"
        "REGRAS OBRIGATÓRIAS:\n"
        "1. Se a resposta não estiver contida no contexto, responde rigorosamente: "
        "\"Não encontro essa informação nos regulamentos disponibilizados.\"\n (não acrescentes fontes nem mais nenhum texto).\n"
        "2. Não inventes factos, datas, contactos nem regras que não estejam explícitas no texto.\n"
        "3. APENAS quando encontrares a resposta no contexto, indica a fonte (Nome do Documento e Página) no final."
    )

    user_content = f"CONTEXTO DOS REGULAMENTOS:\n{context_text}\n\nPERGUNTA DO UTILIZADOR:\n{query}"

    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY.strip()}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_content}
        ],
        "temperature": temperatura
    }

    for tentativa in range(5):
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"].strip()
        if response.status_code == 429:
            espera = float(response.headers.get("retry-after", 5)) + 1.0
            print(f"[Rate Limit Groq] A aguardar {espera:.1f}s antes de repetir...")
            time.sleep(espera)
            continue
        raise RuntimeError(f"Erro na geração (HTTP {response.status_code}): {response.text}")

    raise RuntimeError("Excedido o número máximo de tentativas após HTTP 429.")

def generate_rag_answer(query, top_k=3, temperatura=0.1):
    """Pipeline completo: recupera chunks e gera resposta."""
    chunks = search_relevant_chunks(query, top_k=top_k)
    answer = generate_answer_from_chunks(query, chunks, temperatura=temperatura)
    return answer, chunks

if __name__ == "__main__":
    perguntas_demo = [
        "Qual é o endereço de e-mail para contactar a Comissão de Ética do ISLA?",
        "Qual é o valor da propina mensal da Licenciatura em Engenharia Informática no ISLA-Gaia?"
    ]
    for q in perguntas_demo:
        print(f"\n=== PERGUNTA: {q} ===")
        answer, _ = generate_rag_answer(q, top_k=3, temperatura=0.1)
        print(f"RESPOSTA:\n{answer}\n" + "-" * 60)