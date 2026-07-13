import faiss
import numpy as np

def build_faiss_index(chunks):
    """
    Takes chunks (with embeddings already attached) and builds a searchable FAISS index.
    Returns the index + the chunks list (so we can map results back to text/page).
    """
    # Convert all embeddings into one big numpy array
    vectors = np.array([chunk["embedding"] for chunk in chunks]).astype("float32")

    dimension = vectors.shape[1]  # should be 384, based on our embedding model
    index = faiss.IndexFlatL2(dimension)  # simple, exact similarity search index
    index.add(vectors)  # add all our chunk vectors into the index

    return index


def search_index(query, model, index, chunks, top_k=3):
    """
    Takes a user question, converts it to an embedding, and finds the top_k most similar chunks.
    """
    query_vector = model.encode([query]).astype("float32")

    distances, indices = index.search(query_vector, top_k)

    results = []
    for idx in indices[0]:
        results.append(chunks[idx])

    return results


# Quick test
if __name__ == "__main__":
    from extraction import extract_text_from_pdf
    from chunking import chunk_text
    from embeddings import generate_embeddings, model

    pages = extract_text_from_pdf("sample.pdf")
    chunks = chunk_text(pages)
    chunks = generate_embeddings(chunks)

    index = build_faiss_index(chunks)

    # Try a test question — CHANGE this to something relevant to YOUR sample.pdf content
    test_question = "What is this document about?"
    results = search_index(test_question, model, index, chunks, top_k=3)

    print(f"Question: {test_question}\n")
    for i, r in enumerate(results):
        print(f"--- Result {i+1} (Page {r['page_number']}) ---")
        print(r["text"][:200])
        print()