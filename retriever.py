import os
import chromadb
from read_files import ReadFiles
from chunks import Chunks
from semantic_encoder import SemanticEncoder

class Retriever:
    def __init__(self, docs_dir="docs", chunk_size=1000, overlap_size=200):
        self.docs_dir = docs_dir
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size
        # Inicializa ferramentas
        self.reader = ReadFiles()
        self.chunker = Chunks(chunk_size=chunk_size, overlap_size=overlap_size)

    def build(self, collection_name: str):
        """Lê arquivos e salva no banco vetorial."""
        target_dir = os.path.join(self.docs_dir, collection_name)
        print(f"   ...Lendo arquivos em: {target_dir}")
        
        documents = self.reader.read_from_dir(target_dir)
        if not documents:
            print("   ⚠️ Nenhum documento encontrado nesta pasta.")
            return {"status": "empty", "chunks": 0}
            
        encoder = SemanticEncoder(collection_name=collection_name)
        total_chunks = 0
        print(f"   ...Processando {len(documents)} documentos.")

        for doc in documents:
            chunks = self.chunker.create_chunks_with_metadata(
                doc['content'], 
                source_info={'filename': doc['filename'], 'source': collection_name}
            )
            if chunks:
                texts = [c['chunk_text'] for c in chunks]
                metadatas = [c['source_info'] for c in chunks]
                ids = [f"{collection_name}_{doc['filename']}_{i}" for i in range(len(chunks))]
                encoder.add_documents(texts, metadatas, ids)
                total_chunks += len(chunks)
                
        return {"status": "success", "chunks_created": total_chunks}

    def search(self, query: str, collection_name: str, n_results: int = 5):
        """Busca na coleção específica."""
        try:
            encoder = SemanticEncoder(collection_name=collection_name)
            return encoder.search(query, n_results)
        except Exception as e:
            print(f"❌ Erro na busca: {e}")
            return []
        