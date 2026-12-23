from pathlib import Path
from src.data_loader import DataLoader
from src.vector_store import VectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

base_dir=Path(__file__).resolve().parent.parent
data_path=base_dir/"data"/"raw"/"manuals"
data_loader_object=DataLoader(data_path)
documents=data_loader_object.load_document()
print("Total document",len(documents))
splitter_object=RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=100)
chunks=splitter_object.split_documents(documents)
print("No of chunks",len(chunks))
vector_store_object=VectorStore()
vector_store_object.add_documents(chunks)

query = [
    "What causes bearing overheating?",
    "Why does a centrifugal pump experience cavitation?"
]
retrived_documents,distance=vector_store_object.search(query,k=3)
print(f"User query is :{query}")
print("Retrived Document :-")
for i,document in enumerate(retrived_documents):
    print(f"chunk : {i+1}")
    print(f"Distance : {distance[0][i]}")
    print(document.page_content)
    print("\n\n\n")
