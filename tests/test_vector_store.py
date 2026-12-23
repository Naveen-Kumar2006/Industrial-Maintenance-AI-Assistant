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

queries = [
    "Why is the industrial motor overheating?",
    "What causes bearing overheating?",
    "Why does a centrifugal pump experience cavitation?"
]
for query in queries:
    print("query :",query)
    retrived_documents,distance=vector_store_object.search(query,k=3)
    for i,document in enumerate(retrived_documents):
        print("chunk:",i+1)
        print(document.page_content)
        print("\n\n\n")
