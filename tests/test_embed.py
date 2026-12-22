from src.embedding import Embedding
from sklearn.metrics.pairwise import cosine_similarity

texts = [
    "The machine motor is overheating.",
    "The motor temperature is increasing.",
    "The weather is very cold today."
]

embedding_model = Embedding()
embedding_result = embedding_model.generate_embeddings(texts)
print("Embedding shape:", embedding_result.shape)
similarity = cosine_similarity(embedding_result)
print("Cosine Similarity:")
print(similarity)