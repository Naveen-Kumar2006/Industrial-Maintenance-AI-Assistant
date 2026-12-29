from pathlib import Path
from src.data_loader import DataLoader
from src.document_cleaner import DocumentCleaner
from src.vector_store import VectorStore
from src.rag_pipeline import RAGPipeline


def main():
    base_dir = Path(__file__).resolve().parent.parent
    data_path = base_dir / "data" / "raw" / "manuals"

    vector_store_object = VectorStore()
    index_path=base_dir/"vector_store"

    if (index_path/"index.faiss").exists() and (index_path/"index.pkl").exists():
        print("Exisiting vectore store is founded\n")
        vector_store_object.load(str(index_path))
    else:
        print("Building new vector store........\n")
        loader_object=DataLoader(data_path)
        documents=loader_object.load_documents()

        cleaner_object=DocumentCleaner()
        cleaned_documents=cleaner_object.clean_documents(documents)

        chunks=loader_object.split_documents(cleaned_documents)

        vector_store_object.add_documents(chunks)
        vector_store_object.save(str(index_path))


    queries = [
        "Why is the industrial motor overheating?",
        "Why is a bearing overheating?",
        "What causes pump cavitation?",
        "Why is an industrial motor producing unusual noise?",
        "What causes excessive machine vibration?"
    ]

    for query in queries:
        print("query:", query)

        retrieved_documents= vector_store_object.search(query, k=3)

        print("Top result:", retrieved_documents[0].page_content[:200])

    rag_pipeline_object= RAGPipeline(vector_store_object)

    query = "Why is the industrial motor overheating?"

    answer, retrieved_documents=rag_pipeline_object.answer_question(query, k=3)

    print("User Question:", query)
    print("Generated Answer:")
    print(answer)


if __name__ == "__main__":
    main()