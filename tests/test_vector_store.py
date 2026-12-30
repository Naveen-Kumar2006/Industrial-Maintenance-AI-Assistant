from pathlib import Path
from src.data_loader import DataLoader
from src.document_cleaner import DocumentCleaner
from src.vector_store import VectorStore
from src.rag_pipeline import RAGPipeline
import hashlib
import json

def get_document_fingerprints(data_path):
    fingerprints={}
    pdf_files=sorted(data_path.rglob("*.pdf"))
    for pdf_path in  pdf_files:
        file_hash=hashlib.sha256(pdf_path.read_bytes()).hexdigest()
        relative_path=str(pdf_path.relative_to(data_path))
        fingerprints[relative_path]=file_hash
    return fingerprints

def main():
    base_dir = Path(__file__).resolve().parent.parent
    data_path = base_dir / "data" / "raw" / "manuals"
    index_path = base_dir / "vector_store"
    index_path.mkdir(parents=True, exist_ok=True)
    fingerprint_path = index_path / "document_fingerprints.json"

    vector_store_object=VectorStore()

    current_fingerprints = get_document_fingerprints(data_path)

    if current_fingerprints:
        print("pdf files is found")
    else:
        raise FileNotFoundError("No pdf files is found")

    index_exists = ((index_path / "index.faiss").exists() and (index_path / "index.pkl").exists())

    fingerprints_exist = fingerprint_path.exists()
    rebuild_index = True

    if index_exists and fingerprints_exist:
        with open(fingerprint_path, "r") as file:
            saved_fingerprints = json.load(file)

        if current_fingerprints == saved_fingerprints:
            print("PDF files unchanged.")
            print("Loading existing vector store...\n")

            vector_store_object.load(str(index_path))
            rebuild_index = False

        else:
            print("PDF changes detected.")
            print("Rebuilding vector store...\n")

    else:
        print("No valid existing vector store found.")
        print("Building new vector store...\n")

    if rebuild_index:
        loader_object = DataLoader(data_path)
        documents = loader_object.load_documents()
        cleaner_object = DocumentCleaner()
        cleaned_documents = cleaner_object.clean_documents(documents)
        chunks = loader_object.split_documents(cleaned_documents)
        vector_store_object.add_documents(chunks)
        vector_store_object.save(str(index_path))

        with open(fingerprint_path, "w") as file:
            json.dump(current_fingerprints, file, indent=4)

        print("PDF fingerprints saved successfully.")

    queries = [
        "Why is the industrial motor overheating?",
        "Why is a bearing overheating?",
        "What causes pump cavitation?",
        "Why is an industrial motor producing unusual noise?",
        "What causes excessive machine vibration?"
    ]

    for query in queries:
        print("Query:", query)

        retrieved_documents = vector_store_object.search_with_scores(query, k=3)

        for i, (document, score) in enumerate(retrieved_documents, start=1):
            source = Path(document.metadata["source"]).name
            page = document.metadata["page"] + 1

            print(f"\nResult {i}")
            print(f"Source: {source}")
            print(f"Page: {page}")
            print(f"Distance: {float(score):.4f}")
            print(f"Content: {document.page_content[:200]}")
            

    rag_pipeline_object = RAGPipeline(vector_store_object)
    query = "Why is the industrial motor overheating?"
    answer, retrieved_documents = rag_pipeline_object.answer_question(query,k=3)

    print("User Question:", query)
    print("Generated Answer:")
    print(answer)

    class EmptyVectorStore:
        def search(self, query, k=3):
            return []

    empty_rag_pipeline = RAGPipeline(EmptyVectorStore())

    fallback_answer, fallback_documents = empty_rag_pipeline.answer_question("How do I repair a spacecraft engine?")

    print("Fallback Test:")
    print("Answer:", fallback_answer)
    print("Retrieved documents:", fallback_documents)



if __name__ == "__main__":
    main()