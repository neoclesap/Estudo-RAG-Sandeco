import os
import chromadb
from sentence_transformers import SentenceTransformer
from read_files import ReadFiles
from chunks import Chunks
from datasets import Datasets

def construir_bancos():
    # 1. Pega a lista de datasets do nosso arquivo de configuração
    datasets_info = Datasets().datasets
    
    print(f"🚀 Iniciando a construção de {len(datasets_info)} bancos de dados...")
    
    # 2. Inicializa o cliente ChromaDB
    db_path = "./chroma_db"
    os.makedirs(db_path, exist_ok=True)
    client = chromadb.PersistentClient(path=db_path)
    
    # 3. Inicializa o modelo de embeddings
    model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    
    # 4. Inicializa os auxiliares
    reader = ReadFiles()
    chunker = Chunks(chunk_size=5000, overlap_size=500)

    # 5. Loop: Para cada dataset na lista, cria o banco específico
    for item in datasets_info:
        nome_do_dataset = item['dataset']
        descricao = item['description']
        pasta_docs = os.path.join("docs", nome_do_dataset)
        
        print(f"\n📂 Processando: {nome_do_dataset}")
        print(f"ℹ️  Tema: {descricao}")
        print(f"📁 Pasta: {pasta_docs}")
        
        # Verifica se a pasta existe
        if not os.path.exists(pasta_docs):
            print(f"⚠️  Pasta não encontrada: {pasta_docs}")
            continue
        
        try:
            # 5a. Lê os documentos da pasta
            print(f"   📖 Lendo documentos...")
            documentos = reader.read_from_dir(pasta_docs)
            
            if not documentos:
                print(f"⚠️  Nenhum documento encontrado em {pasta_docs}")
                continue
            
            # 5b. Quebra em chunks
            print(f"   ✂️  Criando chunks...")
            todos_chunks = []
            for doc in documentos:
                chunks_doc = chunker.create_chunks(doc['content'])
                todos_chunks.extend([
                    {
                        'text': chunk,
                        'source': doc['filename']
                    }
                    for chunk in chunks_doc
                ])
            
            print(f"   📦 Total de chunks: {len(todos_chunks)}")
            
            # 5c. Cria ou recupera a coleção no ChromaDB
            try:
                collection = client.get_collection(name=nome_do_dataset)
                print(f"   ♻️  Coleção '{nome_do_dataset}' já existe. Deletando para recriar...")
                client.delete_collection(name=nome_do_dataset)
            except:
                pass
            
            collection = client.create_collection(name=nome_do_dataset)
            
            # 5d. Adiciona os chunks à coleção
            print(f"   🔤 Gerando embeddings e salvando...")
            
            for i, chunk_item in enumerate(todos_chunks):
                chunk_text = chunk_item['text']
                source = chunk_item['source']
                
                # Gera embedding
                embedding = model.encode([chunk_text])[0].tolist()
                
                # Adiciona à coleção
                collection.add(
                    documents=[chunk_text],
                    embeddings=[embedding],
                    metadatas=[{"source": source}],
                    ids=[f"{nome_do_dataset}_{i}"]
                )
                
                if (i + 1) % 50 == 0:
                    print(f"      ✅ {i + 1}/{len(todos_chunks)} chunks processados")
            
            print(f"✅ Sucesso! {len(todos_chunks)} chunks indexados em '{nome_do_dataset}'")
            
        except Exception as e:
            print(f"❌ Erro ao processar {nome_do_dataset}: {e}")
            import traceback
            traceback.print_exc()

    print("\n🏁 Processo finalizado!")

if __name__ == "__main__":
    construir_bancos()