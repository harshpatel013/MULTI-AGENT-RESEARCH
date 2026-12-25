from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

DOCS_DIR = "docs"
DB_DIR = "chroma_db"
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def build_index():
    docs = []
    for f in Path(DOCS_DIR).iterdir():
        if f.suffix == ".pdf":
            docs += PyPDFLoader(str(f)).load()
        elif f.suffix in (".txt", ".md"):
            docs += TextLoader(str(f), encoding="utf-8").load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)
    print(f"Indexed {len(docs)} pages into {len(chunks)} chunks")

db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

def doc_search(question: str, k: int = 3) -> str:
    results = db.similarity_search(question, k=k)
    lines = []
    for i, d in enumerate(results, start=1):
        src = Path(d.metadata.get("source", "?")).name
        page = d.metadata.get("page")
        where = f"{src}, page {page + 1}" if page is not None else src
        lines.append(f"[D{i}] {where}\nURL: {where}\n{d.page_content}\n")
    return "\n".join(lines)

if __name__ == "__main__":
    build_index()
    print(doc_search(input("Test question: ")))