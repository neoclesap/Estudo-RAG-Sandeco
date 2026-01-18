from retriever import Retriever
from augmentation import Augmentation
from generation import Generation
from agentRAG.agenticRAG import AgentRAG 

# 1. Defina sua pergunta aqui para testar no terminal
query = "Como usar dados sintéticos para treinar IA?"
# query = "O que o direito fala sobre abandono afetivo?"

print(f"❓ Pergunta: {query}")
print("-" * 40)

# --- ETAPA 1: O CÉREBRO (AGENTE) ---
print("🧠 Agente analisando qual dataset usar...")
agente = AgentRAG() 
decisao = agente.query(query)

dataset_escolhido = decisao['dataset_name']
motivo = decisao['reasoning']

print(f"🎯 Dataset Definido: {dataset_escolhido}")
print(f"📝 Motivo: {motivo}")
print("-" * 40)

# --- ETAPA 2: A BUSCA (RETRIEVER) ---
print(f"🔍 Buscando documentos na pasta '{dataset_escolhido}'...")
retriever = Retriever()
# Mantemos 3 resultados para ser consistente com o app.py
chunks = retriever.search(query, collection_name=dataset_escolhido, n_results=3)

if chunks:
    # --- ETAPA 3: A RESPOSTA (GERAÇÃO) ---
    print("🤖 Gerando resposta final...")
    
    textos = [c['text'] for c in chunks]
    
    augmentation = Augmentation()
    prompt_final = augmentation.generate_prompt(query, textos)
    
    # O Generation() agora pega automaticamente o modelo padrão que definimos (gemini-flash-latest)
    generation = Generation()
    resposta = generation.generate(prompt_final)
    
    print("\n" + "="*30)
    print("RESPOSTA DO ASSISTENTE:")
    print(resposta)
    print("="*30)

else:
    print(f"❌ Nenhum documento encontrado no dataset '{dataset_escolhido}'.")