import pymupdf
from core.config import Config
from langchain_text_splitters import RecursiveCharacterTextSplitter
from services.embeddings import embeddings
from services.vector_store import index

PDF_PATH = "document/EnterpriseOperations&ComplianceHandbook.pdf"

doc = pymupdf.open(PDF_PATH)
full_text = "\n\n".join(page.get_text() for page in doc)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150,
)

chunks = splitter.split_text(full_text)

def detect_department(chunk: str):
    chunk_lower = chunk.lower()

    if "leave policy" in chunk_lower:
        return "HR"

    if "employee" in chunk_lower:
        return "HR"

    if "invoice" in chunk_lower:
        return "Finance"

    if "budget" in chunk_lower:
        return "Finance"

    if "security" in chunk_lower:
        return "Security"

    if "vendor" in chunk_lower:
        return "Procurement"

    return "General"

vectors = []

for i, chunk in enumerate(chunks):
    vector = embeddings.embed_query(chunk)
    
    vectors.append(
        {
            "id": str(i),
            "values": vector,
            "metadata": {
                "text": chunk,
                "department": detect_department(chunk),
                "document_type": "policy"
            }
        }
    )

index.upsert(vectors)

print ("Done")