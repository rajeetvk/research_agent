from pypdf import PdfReader

CHUNK_SIZE = 1000  # characters in each chunk
OVERLAP = 200      # characters repeated in the next chunk


def load_chunks(path: str):
    chunks = []
    for page_no, page in enumerate(PdfReader(path).pages, start=1):
        text = page.extract_text() or ""
        for start in range(0, len(text), CHUNK_SIZE - OVERLAP):
            piece = text[start : start + CHUNK_SIZE].strip()
            if piece:
                chunks.append({"page": page_no, "text": piece})
    return chunks


if __name__ == "__main__":
    chunks = load_chunks("data/Final_Project_Report.pdf")
    print("Total chunks:", len(chunks))
    for c in chunks[:2]:
        print(f"\n--- page {c['page']} ---\n{c['text']}")