import time
import hashlib
from pathlib import Path
from pypdf import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

DOCS_FOLDER = "docs"
COLLECTION_NAME = "week7_day1_rag"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
MODEL_NAME = "all-MiniLM-L6-v2"

def make_stable_id(source: str, page: int, chunk_idx: int) -> str:
    raw = f"{source}_p{page}_c{chunk_idx}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += size - overlap
    return chunks

def index_documents(folder: str):
    start_total = time.time()
    t0 = time.time()
    files = [f for f in Path(folder).iterdir() if f.suffix.lower() in [".pdf", ".docx", ".txt"]]
    print(f"Loaded {len(files)} docs ({time.time() - t0:.2f}s)")

    t0 = time.time()
    parsed_pages = []
    for file_path in files:
        ext = file_path.suffix.lower()
        if ext == ".pdf":
            reader = PdfReader(str(file_path))
            for i, page in enumerate(reader.pages):
                txt = page.extract_text() or ""
                if txt.strip():
                    parsed_pages.append({"source": file_path.name, "page": i + 1, "section": f"Page {i+1}", "text": txt})
        elif ext == ".docx":
            doc = Document(str(file_path))
            full_text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
            parsed_pages.append({"source": file_path.name, "page": 1, "section": "Document", "text": full_text})
        elif ext == ".txt":
            txt = file_path.read_text(encoding="utf-8", errors="ignore")
            parsed_pages.append({"source": file_path.name, "page": 1, "section": "Text", "text": txt})
    print(f" -> parsed {len(parsed_pages)} pages ({time.time() - t0:.2f}s)")

    t0 = time.time()
    chunks_data = []
    for item in parsed_pages:
        c_list = chunk_text(item["text"])
        for idx, c_text in enumerate(c_list):
            chunks_data.append({
                "id": make_stable_id(item["source"], item["page"], idx),
                "text": c_text,
                "source": item["source"],
                "page": item["page"],
                "section": item["section"]
            })
    print(f" -> {len(chunks_data)} chunks ({time.time() - t0:.2f}s)")

    t0 = time.time()
    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode([c["text"] for c in chunks_data], show_progress_bar=False)
    print(f" -> {len(embeddings)} embeddings ({time.time() - t0:.2f}s)")

    t0 = time.time()
    client = QdrantClient(path="./qdrant_local")
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=embeddings.shape[1], distance=Distance.COSINE)
        )
    points = [
        PointStruct(
            id=c["id"],
            vector=emb.tolist(),
            payload={"text": c["text"], "source": c["source"], "page": c["page"], "section": c["section"]}
        )
        for c, emb in zip(chunks_data, embeddings)
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f" -> stored {len(points)} points ({time.time() - t0:.2f}s) | Total: {time.time() - start_total:.2f}s")

if __name__ == "__main__":
    index_documents(DOCS_FOLDER)
