from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" /"raw"/ "manuals"
PDF_PATH = DATA_PATH / "ai.pdf"
if not PDF_PATH.exists():
    raise FileNotFoundError(f"File not found: {PDF_PATH}")
loader = PyPDFLoader(str(PDF_PATH))
documents = loader.load()
print(f"Total pages: {len(documents)}")
print(documents[0].page_content)