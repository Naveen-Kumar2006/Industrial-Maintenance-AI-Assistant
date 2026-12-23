import pymupdf
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = (BASE_DIR/ "data"/ "raw"/ "manuals"/ "Download Industrial Equipment Maintenance and Troubleshooting Manual (PDF).pdf")
pdf_document = pymupdf.open(PDF_PATH)
header_candidates = []
footer_candidates = []

for page in pdf_document:
    page_height = page.rect.height
    blocks = page.get_text("blocks")
    for block in blocks:
        x0, y0, x1, y1, text, *_ = block
        text = text.strip()
        if not text:
            continue
        if y1 <= page_height * 0.10:
            header_candidates.append(text)
        elif y0 >= page_height * 0.85:
            footer_candidates.append(text)

print("HEADER CANDIDATES")
print(Counter(header_candidates).most_common(10))
print("\nFOOTER CANDIDATES")
print(Counter(footer_candidates).most_common(10))

pdf_document.close()