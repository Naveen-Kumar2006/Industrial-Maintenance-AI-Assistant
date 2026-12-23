import fitz
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = (BASE_DIR/ "data"/ "raw"/ "manuals"/ "Download Industrial Equipment Maintenance and Troubleshooting Manual (PDF).pdf")
pdf_document = fitz.open(PDF_PATH)
print("Total pages:", len(pdf_document))
for page_number in [0, 1, 9]:
    page = pdf_document[page_number]
    print("\n" + "=" * 60)
    print("PAGE:", page_number + 1)
    print("PAGE HEIGHT:", page.rect.height)
    blocks = page.get_text("blocks")
    for block in blocks:
        x0, y0, x1, y1, text, *_ = block
        print("\nText:", text.strip())
        print("Y Position:", y0, "-", y1)