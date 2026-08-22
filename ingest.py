# ingest.py (Architectural Fix: Parent-Child Structural Mapping)
import os
import json
import time
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

PDF_FOLDER = "books"  
VECTOR_DB_FOLDER = "chroma_db"
TRACKER_FILE = "ingested_books.json"  
BATCH_SIZE = 50  

def load_tracker():
    if os.path.exists(TRACKER_FILE):
        try:
            with open(TRACKER_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return []
    return []

def save_tracker(ingested_list):
    with open(TRACKER_FILE, "w") as f:
        json.dump(ingested_list, f, indent=4)

def run_ingestion():
    print("🩺 Starting Parent-Child Structured Ingestion Engine...")
    print("-----------------------------------------------------")
    
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    
    if not os.path.exists(PDF_FOLDER):
        os.makedirs(PDF_FOLDER)
        print(f"📁 Created '{PDF_FOLDER}/' folder. Place your medical PDFs inside!")
        return

    all_pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.endswith(".pdf")]
    if not all_pdf_files:
        print("⚠️ No PDFs found inside the 'books/' directory.")
        return

    # Auto-detect if vector database was deleted
    if not os.path.exists(VECTOR_DB_FOLDER):
        print("🧹 Database folder not found. Auto-resetting tracking history...")
        already_ingested = []
        if os.path.exists(TRACKER_FILE):
            os.remove(TRACKER_FILE)
    else:
        already_ingested = load_tracker()

    new_pdf_files = [f for f in all_pdf_files if f not in already_ingested]
    
    if not new_pdf_files:
        print("✨ Database is fully synchronized with your book folder!")
        return
        
    print(f"🆕 Processing {len(new_pdf_files)} new book(s): {new_pdf_files}")

    # Child Splitter: Highly localized targeting
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_child_documents = []
    
    for pdf_file in new_pdf_files:
        pdf_path = os.path.join(PDF_FOLDER, pdf_file)
        print(f"📚 Mapping structural context for {pdf_file}...")
        try:
            loader = PyPDFLoader(pdf_path)
            for page in loader.lazy_load():
                parent_text = page.page_content.strip()
                if not parent_text:
                    continue
                
                # Split this specific parent page into small child vectors
                child_chunks = child_splitter.split_text(parent_text)
                
                for i, child_text in enumerate(child_chunks):
                    # Attach the whole unbroken parent page as a metadata field!
                    metadata = {
                        **page.metadata,
                        "source_file": pdf_file,
                        "parent_context": parent_text,
                        "chunk_index": i
                    }
                    all_child_documents.append(Document(page_content=child_text, metadata=metadata))
                    
        except Exception as e:
            print(f"❌ Structural parsing failure on {pdf_file}: {e}")
            continue

    total_chunks = len(all_child_documents)
    if total_chunks == 0:
        print("⚠️ Failed to parse valid text blocks.")
        return

    print(f"🧩 Mapped {total_chunks} highly targeted search chunks to parent document contexts.")

    db_exists = os.path.exists(VECTOR_DB_FOLDER)
    if db_exists:
        print(f"📦 Connecting to existing database...")
        db = Chroma(persist_directory=VECTOR_DB_FOLDER, embedding_function=embeddings)
        start_idx = 0
    else:
        print(f"📦 Constructing fresh persistent database structure...")
        first_batch = all_child_documents[:BATCH_SIZE]
        db = Chroma.from_documents(
            documents=first_batch,
            embedding=embeddings,
            persist_directory=VECTOR_DB_FOLDER
        )
        print(f"✅ Database initialized with {len(first_batch)} chunks.")
        start_idx = BATCH_SIZE

    if start_idx < total_chunks:
        print(f"📥 Batch-indexing {total_chunks - start_idx} chunks safely...")
        for i in range(start_idx, total_chunks, BATCH_SIZE):
            batch = all_child_documents[i : i + BATCH_SIZE]
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    db.add_documents(documents=batch)
                    print(f"   Indexed [{i} to {min(i + BATCH_SIZE, total_chunks)}] of {total_chunks}...")
                    break
                except Exception as e:
                    if attempt < max_retries - 1:
                        print(f"⚠️ Connection interrupted. Retrying in 3s... (Attempt {attempt + 1}/{max_retries})")
                        time.sleep(3)
                    else:
                        print(f"❌ Hard failure writing database batch: {e}")
                        raise e

    updated_tracker = list(set(already_ingested + new_pdf_files))
    save_tracker(updated_tracker)
    print(f"\n🎉 Successfully ingested: {len(new_pdf_files)} books indexed without context loss.")

if __name__ == "__main__":
    run_ingestion()