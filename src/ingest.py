import os
import re
from pypdf import PdfReader

# Caminho para a pasta onde estão os 4 PDFs
RAW_DATA_DIR = os.path.join("data", "raw")

def extract_pages_from_pdfs(pdf_folder):
    """Lê todos os PDFs da pasta e extrai o texto página a página com metadados."""
    documents = []
    if not os.path.exists(pdf_folder):
        raise FileNotFoundError(f"A pasta {pdf_folder} não existe. Verifica a estrutura de pastas.")

    files = [f for f in os.listdir(pdf_folder) if f.endswith(".pdf")]
    
    if not files:
        print(f"Aviso: Nenhum ficheiro PDF encontrado em {pdf_folder}")
        return documents

    for file in files:
        pdf_path = os.path.join(pdf_folder, file)
        reader = PdfReader(pdf_path)
        
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text:
                # Limpeza básica de quebras de linha excessivas e espaços múltiplos
                clean_text = re.sub(r'\s+', ' ', text).strip()
                documents.append({
                    "text": clean_text,
                    "documento": file,
                    "pagina": page_num
                })
                
    return documents

def create_chunks(documents, chunk_size=500, chunk_overlap=50):
    """Divide o texto das páginas em blocos menores (chunks) com sobreposição."""
    chunks = []
    for doc in documents:
        text = doc["text"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk_str = text[start:end]
            
            chunks.append({
                "text": chunk_str,
                "documento": doc["documento"],
                "pagina": doc["pagina"],
                "start_char": start,
                "end_char": min(end, len(text))
            })
            
            # Avança a janela respeitando a sobreposição (overlap)
            start += chunk_size - chunk_overlap
            
    return chunks

if __name__ == "__main__":
    print("--- 1. Extração de Texto dos PDFs ---")
    pages = extract_pages_from_pdfs(RAW_DATA_DIR)
    print(f"Sucesso: {len(pages)} páginas extraídas no total.\n")

    print("--- 2. Processamento e Chunking ---")
    all_chunks = create_chunks(pages, chunk_size=500, chunk_overlap=50)
    print(f"Sucesso: {len(all_chunks)} chunks gerados no total.\n")

    print("--- 3. Validação do Primeiro Chunk ---")
    if all_chunks:
        sample = all_chunks[0]
        print(f"Documento Fonte : {sample['documento']}")
        print(f"Página          : {sample['pagina']}")
        print(f"Tamanho do Chunk: {len(sample['text'])} caracteres")
        print(f"Amostra de Texto:\n\"{sample['text'][:200]}...\"\n")