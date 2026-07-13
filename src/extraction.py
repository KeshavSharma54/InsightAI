import fitz  # PyMuPDF
from docx import Document
import csv
def extract_text_from_pdf(file_path, doc_name):
    """
    Opens a PDF and extracts text from every page.
    Now also tags each page with which document it came from.
    """
    document = fitz.open(file_path)
    pages_data = []

    for page_number in range(len(document)):
        page = document[page_number]
        text = page.get_text()
        pages_data.append({
            "doc_name": doc_name,
            "page_number": page_number + 1,
            "text": text
        })

    document.close()
    return pages_data
def extract_text_from_docx(file_path, doc_name):
    document = Document(file_path)
    full_text = []

    for para in document.paragraphs:
        if para.text.strip():
            full_text.append(para.text)

    combined_text = "\n".join(full_text)

    return [{
        "doc_name": doc_name,
        "page_number": 1,
        "text": combined_text
    }]
def extract_text_from_csv(file_path, doc_name):
    rows_text = []

    with open(file_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        headers = next(reader, [])

        for row in reader:
            row_text = ", ".join(f"{headers[i]}: {value}" for i, value in enumerate(row) if i < len(headers))
            rows_text.append(row_text)

    combined_text = "\n".join(rows_text)

    return [{
        "doc_name": doc_name,
        "page_number": 1,
        "text": combined_text
    }]
def extract_text(file_path, doc_name):
    if file_path.lower().endswith(".pdf"):
        return extract_text_from_pdf(file_path, doc_name)
    elif file_path.lower().endswith(".docx"):
        return extract_text_from_docx(file_path, doc_name)
    elif file_path.lower().endswith(".csv"):
        return extract_text_from_csv(file_path, doc_name)
    else:
        raise ValueError(f"Unsupported file type: {file_path}")