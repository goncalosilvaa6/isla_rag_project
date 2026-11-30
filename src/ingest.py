"""Ingestão: extração de texto (com OCR para PDFs digitalizados), limpeza de
cabeçalhos/rodapés repetidos e segmentação (chunking)."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RAW_DATA_DIR, PAGES_CACHE, CHUNK_SIZE, CHUNK_OVERLAP

# Abaixo deste nº de caracteres a página é tratada como imagem (PDF digitalizado) -> OCR
MIN_CHARS_TEXT_LAYER = 50
# Uma linha que surge em >= esta fração das páginas do documento é cabeçalho/rodapé
REPEATED_LINE_RATIO = 0.4
MIN_PAGES_FOR_REPEAT_DETECTION = 3

# Padrões típicos de numeração/rodapé que variam de página para página
NOISE_PATTERNS = [
    re.compile(r"^\s*p[áa]gina\s+\d+\s+de\s+\d+\s*$", re.I),   # "Página 2 de 6"
    re.compile(r"^\s*\[?\d+\s*/\s*\d+\]?(\s+\S+/\d{4})?\s*$"),  # "[2/5] RI/2014"
    re.compile(r"^\s*\d{1,3}\s*$"),                             # número de página isolado
]


def _ocr_page(pdf_path, page_index):
    """OCR (Tesseract, português) de uma página. Requer pytesseract, pypdfium2 e o Tesseract instalado."""
    import pypdfium2 as pdfium
    import pytesseract
    page = pdfium.PdfDocument(str(pdf_path))[page_index]
    image = page.render(scale=300 / 72).to_pil()  # 300 dpi
    return pytesseract.image_to_string(image, lang="por")


def _raw_pages(pdf_path):
    """Devolve o texto bruto (com quebras de linha) de cada página; usa OCR quando não há texto."""
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if len(text.strip()) < MIN_CHARS_TEXT_LAYER and len(page.images) > 0:
            text = _ocr_page(pdf_path, i)
        pages.append(text)
    return pages


def _normalize_line(line):
    """Chave de comparação: minúsculas, sem dígitos nem pontuação (tolera ruído de OCR)."""
    return re.sub(r"[\W\d_]+", " ", line.lower()).strip()


def remove_repeated_lines(pages):
    """Remove cabeçalhos/rodapés: linhas repetidas na maioria das páginas e padrões de numeração."""
    repeated = set()
    if len(pages) >= MIN_PAGES_FOR_REPEAT_DETECTION:
        counts = Counter()
        for text in pages:
            counts.update({_normalize_line(l) for l in text.splitlines() if len(_normalize_line(l)) > 3})
        limite = max(2, REPEATED_LINE_RATIO * len(pages))
        repeated = {k for k, v in counts.items() if v >= limite}

    cleaned = []
    for text in pages:
        kept = []
        for line in text.splitlines():
            if any(p.match(line) for p in NOISE_PATTERNS):
                continue
            if _normalize_line(line) in repeated:
                continue
            kept.append(line)
        # Colapsa espaços e quebras de linha (como na Fase 2)
        cleaned.append(re.sub(r"\s+", " ", " ".join(kept)).strip())
    return cleaned


def extract_pages_from_pdfs(pdf_folder=RAW_DATA_DIR, use_cache=True, clean_headers=True):
    """Lê os PDFs e devolve [{text, documento, pagina}] (página física, base 1).

    O texto bruto (após OCR) fica em cache (data/processed/pages.json); a limpeza
    de cabeçalhos é sempre aplicada depois, para poder ser ligada/desligada nos testes.
    """
    pdf_folder = Path(pdf_folder)
    if not pdf_folder.exists():
        raise FileNotFoundError(f"A pasta {pdf_folder} não existe.")

    if use_cache and PAGES_CACHE.exists():
        raw = json.loads(PAGES_CACHE.read_text(encoding="utf-8"))
    else:
        raw = {}
        for pdf in sorted(pdf_folder.glob("*.pdf")):
            raw[pdf.name] = _raw_pages(pdf)
        PAGES_CACHE.parent.mkdir(parents=True, exist_ok=True)
        PAGES_CACHE.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")

    documents = []
    for nome, pages in raw.items():
        pages = remove_repeated_lines(pages) if clean_headers else [re.sub(r"\s+", " ", p).strip() for p in pages]
        for num, text in enumerate(pages, start=1):
            if text:
                documents.append({"text": text, "documento": nome, "pagina": num})
    return documents


def create_chunks(documents, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """Divide o texto de cada página em blocos de `chunk_size` caracteres com sobreposição."""
    chunks = []
    passo = chunk_size - chunk_overlap
    for doc in documents:
        text = doc["text"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append({
                "text": text[start:end],
                "documento": doc["documento"],
                "pagina": doc["pagina"],
                "start_char": start,
                "end_char": min(end, len(text)),
            })
            if end >= len(text):  # evita um último bloco só com sobreposição
                break
            start += passo
    return chunks


if __name__ == "__main__":
    pages = extract_pages_from_pdfs()
    print(f"{len(pages)} páginas com texto.")
    chunks = create_chunks(pages)
    print(f"{len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}).")
    for c in chunks[:2]:
        print(f"\n{c['documento']} p.{c['pagina']} ({len(c['text'])} car.): {c['text'][:200]}...")
