"""
RAG Ingestion Pipeline: Ingests 20+ domain markdown documents into vector database
"""

import os
import glob
import re
from typing import List, Dict, Any
from src.config import Config

class KnowledgeIngester:
    def __init__(self, kb_dir: str = Config.KNOWLEDGE_BASE_DIR, chroma_dir: str = Config.CHROMA_DB_DIR):
        self.kb_dir = kb_dir
        self.chroma_dir = chroma_dir

    def load_documents(self) -> List[Dict[str, Any]]:
        documents = []
        md_files = glob.glob(os.path.join(self.kb_dir, "*.md"))
        
        for file_path in sorted(md_files):
            filename = os.path.basename(file_path)
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
                
            documents.append({
                "source": filename,
                "path": file_path,
                "content": content
            })
        return documents

    def chunk_document(self, doc: Dict[str, Any], chunk_size: int = Config.CHUNK_SIZE, overlap: int = Config.CHUNK_OVERLAP) -> List[Dict[str, Any]]:
        chunks = []
        text = doc["content"]
        source = doc["source"]
        
        # Simple heading or paragraph-aware chunking
        paragraphs = text.split("\n\n")
        current_chunk = ""
        chunk_idx = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
                
            if len(current_chunk) + len(para) + 2 <= chunk_size:
                current_chunk += ("\n\n" + para) if current_chunk else para
            else:
                if current_chunk:
                    chunks.append({
                        "id": f"{source}_chunk_{chunk_idx}",
                        "source": source,
                        "text": current_chunk.strip()
                    })
                    chunk_idx += 1
                # Handle overlap
                current_chunk = current_chunk[-overlap:] + "\n\n" + para if overlap > 0 else para

        if current_chunk:
            chunks.append({
                "id": f"{source}_chunk_{chunk_idx}",
                "source": source,
                "text": current_chunk.strip()
            })
            
        return chunks

    def process_and_ingest(self) -> List[Dict[str, Any]]:
        raw_docs = self.load_documents()
        all_chunks = []
        for doc in raw_docs:
            all_chunks.extend(self.chunk_document(doc))
        print(f"Loaded {len(raw_docs)} documents into {len(all_chunks)} chunks.")
        return all_chunks
