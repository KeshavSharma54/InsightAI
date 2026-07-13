from sentence_transformers import SentenceTransformer

# Load a pretrained model that converts text into meaning-vectors
# "all-MiniLM-L6-v2" is small, fast, and good enough for this project
model = SentenceTransformer('all-MiniLM-L6-v2')

def generate_embeddings(chunks):
    """
    Takes a list of chunk dictionaries and adds an 'embedding' (vector) to each.
    """
    texts = [chunk["text"] for chunk in chunks]   # pull out just the text from each chunk
    vectors = model.encode(texts)                  # convert all texts into vectors at once

    for i, chunk in enumerate(chunks):
        chunk["embedding"] = vectors[i]

    return chunks


# Quick test
if __name__ == "__main__":
    from extraction import extract_text_from_pdf
    from chunking import chunk_text

    pages = extract_text_from_pdf("sample.pdf")
    chunks = chunk_text(pages)
    chunks_with_embeddings = generate_embeddings(chunks)

    print(f"Total chunks: {len(chunks_with_embeddings)}")
    print("Embedding of first chunk (first 10 numbers only):")
    print(chunks_with_embeddings[0]["embedding"][:10])
    print("Length of embedding vector:", len(chunks_with_embeddings[0]["embedding"]))
    