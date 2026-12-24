from pathlib import Path
from src.data_loader import DataLoader
from src.document_cleaner import DocumentCleaner
from src.vector_store import VectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

base_dir = Path(__file__).resolve().parent.parent
data_path = base_dir / "data" / "raw" / "manuals"
data_loader_object = DataLoader(data_path)
documents = data_loader_object.load_document()
print("Total documents:", len(documents))
cleaner_object = DocumentCleaner()
cleaned_documents = cleaner_object.clean_documents(documents)
print("Cleaned documents:", len(cleaned_documents))
splitter_object = RecursiveCharacterTextSplitter(chunk_size=750,chunk_overlap=150)

chunks = splitter_object.split_documents(cleaned_documents)

print("Total chunks:", len(chunks))

vector_store_object = VectorStore()
vector_store_object.add_documents(chunks)

queries = [
    "Why is the industrial motor overheating?",
    "What causes bearing overheating?",
    "Why does a centrifugal pump experience cavitation?"
]
for query in queries:
    print("\nQuery:", query)
    retrieved_documents, distances = vector_store_object.search(query,k=3)
    for i, document in enumerate(retrieved_documents):
        print(f"\nChunk: {i+1}")
        print(document.page_content)