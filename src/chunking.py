def chunk_text(pages_data, chunk_size=500, overlap=50):
    chunks = []
    chunk_id = 0

    for page in pages_data:
        words = page["text"].split()
        start = 0

        while start < len(words):
            end = start + chunk_size
            chunk_words = words[start:end]
            chunk_text_value = " ".join(chunk_words)

            if chunk_text_value.strip():
                chunks.append({
                    "chunk_id": chunk_id,
                    "doc_name": page["doc_name"],
                    "page_number": page["page_number"],
                    "text": chunk_text_value
                })
                chunk_id += 1

            start += (chunk_size - overlap)

    return chunks