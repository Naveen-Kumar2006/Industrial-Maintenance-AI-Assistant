from pathlib import Path
from src.data_loader import DataLoader
from src.document_cleaner import DocumentCleaner
from src.vector_store import VectorStore
from src.rag_pipeline import RAGPipeline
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
embedding_model = vector_store_object.embedding_model_object.model
texts = [chunk.page_content for chunk in chunks]
tokenized = embedding_model.tokenizer(texts,padding=False,truncation=False)
token_lengths = [len(ids) for ids in tokenized["input_ids"]]
max_length = embedding_model.max_seq_length

print("Embedding Token Analysis")
print("Model maximum sequence length:", max_length)
print("Longest chunk token length:", max(token_lengths))

if max_length is None:
    print("Chunks exceeding maximum: unavailable (maximum sequence length is not set)")
else:
    print("Chunks exceeding maximum:", sum(length > max_length for length in token_lengths))

embedding_model=vector_store_object.embedding_model_object.model
vector_store_object.add_documents(chunks)

rag_pipeline_object = RAGPipeline(vector_store_object)
query = "Why is the industrial motor overheating?"
context,retrieved_documents,distances=(rag_pipeline_object.retrieve_context(query,k=3))
prompt=rag_pipeline_object.build_prompt(query,context)
print("GENERATED PROMPT:" ,prompt)

queries = [
    "Why is the industrial motor overheating?",
    "What causes bearing overheating?",
    "Why does a centrifugal pump experience cavitation?"
]

for query in queries:
    print("\n" + "=" * 70)
    print("User Question:", query)
    context, retrieved_documents, distances = (rag_pipeline_object.retrieve_context(query, k=3))
    print("\nRetrieved Context:")
    print(context)
    print("\nNumber of retrieved documents:", len(retrieved_documents))
    print("=" * 70)


query = "Why is the industrial motor overheating?"
answer,retrived_documents,distances=(rag_pipeline_object.answer_question(query,k=3))
print("*"*70)
print("generated answer")
print(answer)