import faiss
import numpy as np

dimension = 384

# Initialize FAISS index
index = faiss.IndexFlatL2(dimension)

print("FAISS index initialized successfully!")
print("Vector dimensions:", index.d)
print("Total vectors:", index.ntotal)

# Create 3 sample vectors
vectors = np.random.random((3, dimension)).astype("float32")

# Add vectors to FAISS
index.add(vectors)

print("\nVectors added successfully!")
print("Total vectors:", index.ntotal)