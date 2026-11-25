import os
import requests
from retriever import search_relevant_chunks

# COLA A TUA CHAVE DA GROQ AQUI (Começa por gsk_...):
GROQ_API_KEY = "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"

def get_best_groq_model(api_key):
    """Escolhe automaticamente um modelo de texto válido da lista de modelos ativos na tua conta."""
    url = "https://api.groq.com/openai/v1/models"
    headers = {"Authorization": f"Bearer {api_key.strip()}"}
    
    try:
        response = requests.get(url, headers=headers)
        if response.status_code == 200:
            models_data = response.json().get("data", [])
            model_ids = [m["id"] for m in models_data]
            
            # Lista de modelos de texto compatíveis detetados na tua conta
            preferred_models = [
                "openai/gpt-oss-120b",
                "qwen/qwen3.8-27b",
                "openai/gpt-oss-20b",
                "allam-2-7b"
            ]
            
            for model in preferred_models:
                if model in model_ids:
                    return model
                    
            # Fallback: Seleciona o primeiro modelo que não seja de áudio nem de proteção
            for m_id in model_ids:
                if not any(x in m_id.lower() for x in ["whisper", "guard", "orpheus"]):
                    return m_id
            return model_ids[0]
        else:
            print(f"[ERRO DE AUTENTICAÇÃO - HTTP {response.status_code}]: {response.text}")
            return None
    except Exception as e:
        print(f"[ERRO DE CONEXÃO]: {e}")
        return None

def generate_rag_answer(query, top_k=3):
    """Procura os chunks relevantes no ChromaDB e gera a resposta final via Groq API."""
    
    # 1. Selecionar o modelo de texto correto
    model_name = get_best_groq_model(GROQ_API_KEY)
    if not model_name:
        raise RuntimeError("Impossível prosseguir sem um modelo ativo na Groq.")
        
    print(f"-> A utilizar o modelo de texto ativo: '{model_name}'")

    # 2. Recuperar os excertos mais semelhantes do ChromaDB
    chunks = search_relevant_chunks(query, top_k=top_k)
    if not chunks:
        return "Não foram encontrados documentos relevantes na base de dados.", []

    # 3. Formatar o contexto documental para o Prompt
    context_text = ""
    for idx, chunk in enumerate(chunks, start=1):
        context_text += (
            f"\n--- FONTE [{idx}] ---\n"
            f"Documento: {chunk['documento']}\n"
            f"Página: {chunk['pagina']}\n"
            f"Texto: {chunk['text']}\n"
        )

    # 4. Construir o Prompt com Guardrails
    system_prompt = f"""És um assistente académico oficial do ISLA - Gaia. 
Responde à pergunta do utilizador utilizando EXCLUSIVAMENTE o contexto fornecido abaixo.

REGRAS OBRIGATÓRIAS:
1. Se a resposta não estiver contida no contexto, responde rigorosamente: "Não encontro essa informação nos regulamentos disponibilizados."
2. Não inventes factos, datas, contactos nem regras que não estejam explícitas no texto.
3. Indica SEMPRE a fonte (Nome do Documento e Página) no final da tua resposta.

CONTEXTO DOS REGULAMENTOS:
{context_text}

PERGUNTA DO UTILIZADOR:
{query}

RESPOSTA:"""

    # 5. Enviar pedido de geração de texto à Groq
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY.strip()}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": system_prompt}],
        "temperature": 0.1
    }
    
    response = requests.post(url, headers=headers, json=payload)
    if response.status_code == 200:
        return response.json()["choices"][0]["message"]["content"], chunks
    else:
        raise RuntimeError(f"Erro na geração (HTTP {response.status_code}): {response.text}")

if __name__ == "__main__":
    test_query = "Qual é o endereço de e-mail para contactar a Comissão de Ética do ISLA?"
    print(f"--- Pergunta: '{test_query}' ---\n")
    
    answer, sources = generate_rag_answer(test_query, top_k=3)
    
    print("\n=== RESPOSTA DA IA Generativa (Groq) ===")
    print(answer)
    print("========================================")