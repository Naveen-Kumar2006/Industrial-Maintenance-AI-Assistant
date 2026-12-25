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

    splitter = RecursiveCharacterTextSplitter(chunk_size=750,chunk_overlap=150)

    chunks = splitter.split_documents(cleaned_documents)

    print("Total chunks:", len(chunks))
    
    vector_store = VectorStore()
    vector_store.add_documents(chunks)

    rag_pipeline = RAGPipeline(vector_store)

    query = "Why is the industrial motor overheating?"

    answer, retrieved_documents, distances = (
    rag_pipeline.answer_question(query, k=3)
    )

    print("User Question:", query)

    print("Retrieved Documents:")

    for i, (document, distance) in enumerate(
        zip(retrieved_documents, distances[0]), start=1
    ):
        print(f"\nRank: {i}")
        print(f"Distance: {distance:.4f}")
        print(document.page_content[:200])

    print("\nGenerated Answer:")
    print(answer)


if __name__ == "__main__":
    main()