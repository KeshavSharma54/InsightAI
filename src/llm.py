import time
from google import genai
import os
from dotenv import load_dotenv

# Load the API key from .env file
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def generate_answer(question, relevant_chunks, max_retries=3):
    context = ""
    for chunk in relevant_chunks:
        context += f"[Document: {chunk['doc_name']}, Page {chunk['page_number']}]: {chunk['text']}\n\n"

    prompt = f"""You are a helpful assistant that answers questions using ONLY the provided context below.
If the answer is not present in the context, say "I could not find this information in the document."
Do not use any outside knowledge.

Context:
{context}

Question: {question}

Answer clearly and concisely. At the end, mention which page number(s) you used.
"""

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model="gemini-flash-latest",
                contents=prompt
            )
            return response.text
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(3)
                continue
            else:
                return "⚠️ The AI service is currently experiencing high demand. Please try asking your question again in a moment."



# Quick test
if __name__ == "__main__":
    from extraction import extract_text_from_pdf
    from chunking import chunk_text
    from embeddings import generate_embeddings, model as embed_model
    from vectorstore import build_faiss_index, search_index

    pages = extract_text_from_pdf("sample.pdf")
    chunks = chunk_text(pages)
    chunks = generate_embeddings(chunks)
    index = build_faiss_index(chunks)

    question = "What is this document about?"  # change this to something relevant to your PDF
    results = search_index(question, embed_model, index, chunks, top_k=3)

    answer = generate_answer(question, results)
    print("Question:", question)
    print("\nAnswer:\n", answer)