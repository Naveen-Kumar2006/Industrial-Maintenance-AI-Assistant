from pathlib import Path
from src.data_loader import DataLoader
from src.document_cleaner import DocumentCleaner

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "manuals"
loader = DataLoader(DATA_PATH)
documents = loader.load_document()
cleaner = DocumentCleaner()
cleaned_documents = cleaner.clean_documents(documents)

print("original documents:", len(documents))
print("cleaned documents:", len(cleaned_documents))
print("cleaned page 10:")
print(cleaned_documents[9].page_content)