import os
import glob
from pypdf import PdfReader
import chromadb
from chromadb.utils import embedding_functions

# --- CONFIGURAÇÕES ---
DOCS_BASE_FOLDER = "./docs"  # Pasta raiz
DB_PATH = "./chroma_db"      # Onde o banco será salvo

class ReadFiles:
    def __init__(self):
        pass

    def read_from_dir(self, directory_path):
        documents = []
        # Procura arquivos nestas extensões
        extensions = ['*.txt', '*.md', '*.pdf']
        files = []
        
        for ext in extensions:
            # Busca arquivos dentro da subpasta específica
            files.extend(glob.glob(os.path.join(directory_path, ext)))
            
        print(f"   📂 Lendo pasta '{os.path.basename(directory_path)}': {len(files)} arquivos encontrados.")

        for file_path in files:
            filename = os.path.basename(file_path)
            content = ""
            
            try:
                if file_path.endswith('.pdf'):
                    reader = PdfReader(file_path)
                    for page in reader.pages:
                        extracted = page.extract_text()
                        if extracted:
                            content += extracted + "\n"
                else:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                
                if content.strip():
                    documents.append({
                        'content': content,
                        'filename': filename
                    })
                    print(f"      ✅ Arquivo processado: {filename}")
                    
            except Exception as e:
                print(f"      ❌ Erro ao ler {filename}: {e}")
                
        return documents

def chunk_text(text, chunk_size=1000, overlap=200):
    """Quebra o texto em pedaços para vetorização"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def process_ingestion():
    print("🚀 INICIANDO INGESTÃO MULTI-DATASET...")
    
    # 1. Verifica pasta base
    if not os.path.exists(DOCS_BASE_FOLDER):
        print(f"🛑 Erro: A pasta '{DOCS_BASE_FOLDER}' não existe.")
        return

    # 2. Conecta ao Banco
    print(f"💾 Conectando ao ChromaDB em '{DB_PATH}'...")
    client = chromadb.PersistentClient(path=DB_PATH)
    
    # Função de Embedding (Open Source, roda local)
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )

    # 3. Identifica Subpastas (Cada subpasta vira uma Coleção)
    subfolders = [f.path for f in os.scandir(DOCS_BASE_FOLDER) if f.is_dir()]
    
    if not subfolders:
        print("⚠️ Nenhuma subpasta encontrada em 'docs'. Crie pastas como 'docs/direito_constitucional'.")
        return

    reader = ReadFiles()

    # 4. Loop por cada subpasta (dataset)
    for folder_path in subfolders:
        # O nome da coleção será o nome da pasta (ex: synthetic_dataset)
        collection_name = os.path.basename(folder_path)
        print(f"\n🔹 Processando Dataset: [{collection_name}]")
        
        # Ler arquivos desta pasta
        docs = reader.read_from_dir(folder_path)
        if not docs:
            print("      ⚠️ Pasta vazia, pulando...")
            continue

        # Recriar a coleção (Delete/Create para garantir limpeza)
        try:
            client.delete_collection(name=collection_name)
        except:
            pass # Se não existir, segue o baile
            
        collection = client.create_collection(name=collection_name, embedding_function=ef)

        # Inserir no Banco
        chunks_count = 0
        for doc in docs:
            chunks = chunk_text(doc['content'])
            if not chunks: continue
            
            ids = [f"{doc['filename']}_{i}" for i in range(len(chunks))]
            metadatas = [{"filename": doc['filename'], "source": "pdf"} for _ in chunks]
            
            collection.add(
                documents=chunks,
                ids=ids,
                metadatas=metadatas
            )
            chunks_count += len(chunks)
            
        print(f"      ✨ Sucesso! {chunks_count} chunks gravados na coleção '{collection_name}'.")

    print("\n🏁 INGESTÃO CONCLUÍDA! O sistema está pronto.")

if __name__ == "__main__":
    process_ingestion()