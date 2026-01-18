import os
from retriever import Retriever
from datasets import Datasets

def construir_bancos():
    # 1. Pega a lista de datasets do nosso arquivo de configuração
    datasets_info = Datasets().datasets
    
    print(f"🚀 Iniciando a construção de {len(datasets_info)} bancos de dados...")

    # 2. Configura o Retriever apontando para a pasta geral 'docs'
    # O retriever do Sandeco geralmente espera que dentro de 'docs' existam as subpastas
    retriever = Retriever(docs_dir="docs")

    # 3. Loop: Para cada dataset na lista, cria o banco específico
    for item in datasets_info:
        nome_do_dataset = item['dataset']
        descricao = item['description']
        
        print(f"\n📂 Processando: {nome_do_dataset}")
        print(f"ℹ️  Tema: {descricao}")
        
        try:
            # O método .build() vai procurar a pasta docs/{nome_do_dataset}
            stats = retriever.build(collection_name=nome_do_dataset)
            print(f"✅ Sucesso! Documentos processados: {stats}")
        except Exception as e:
            print(f"❌ Erro ao processar {nome_do_dataset}: {e}")

    print("\n🏁 Processo finalizado!")

if __name__ == "__main__":
    construir_bancos()