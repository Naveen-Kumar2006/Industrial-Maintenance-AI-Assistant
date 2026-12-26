from pathlib import Path
from src.data_loader import DataLoader
from src.document_cleaner import DocumentCleaner
from src.vector_store import VectorStore
from src.rag_pipeline import RAGPipeline
from langchain_text_splitters import RecursiveCharacterTextSplitter

def main():
    base_dir = Path(__file__).resolve().parent.parent
    data_path = base_dir / "data" / "raw" / "manuals"

    loader = DataLoader(data_path)
    documents = loader.load_document()

    print("Total documents:", len(documents))

    cleaner = DocumentCleaner()
    cleaned_documents = cleaner.clean_documents(documents)

    print("Cleaned documents:", len(cleaned_documents))

    splitter_object= RecursiveCharacterTextSplitter(
        chunk_size=750,
        chunk_overlap=150
    )

    chunks = splitter_object.split_documents(cleaned_documents)

    print("Total chunks:", len(chunks))

    vector_store_object = VectorStore()
    vector_store_object.add_documents(chunks)

    queries = [
        "Why is the industrial motor overheating?",
        "Why is a bearing overheating?",
        "What causes pump cavitation?",
        "Why is an industrial motor producing unusual noise?",
        "What causes excessive machine vibration?"
    ]

    for query in queries:
        print("\nQuery:", query)

        retrieved_documents, distances = vector_store_object.search(query, k=3)

        print("Top result:", retrieved_documents[0].page_content[:200])
        print("Distance:", distances[0][0])

    
    rag_pipeline = RAGPipeline(vector_store_object)

    query = "Why is the industrial motor overheating?"

    answer, retrieved_documents, distances = (
        rag_pipeline.answer_question(query, k=3)
    )

    print("User Question:", query)
    print("Generated Answer:")
    print(answer)

if __name__ == "__main__":
    main()
