# ==============================================================================
# 📂 NOME DO ARQUIVO: main_busca.py    (O Chefe, Maestro Orquestrador)
# ==============================================================================
# 🎯 OBJETIVO:
#    Atuar como o "Chefe" ou "Gerente" (Orquestrador) do sistema RAG.
#    Coordena os funcionários (Agente, Retriever, Memória) para responder ao usuário.
#    
#    É o chefe de salão. Ele recebe o cliente (você), chama o garçom, grita para a cozinha e 
#    garante que o prato chegue na mesa. Ele não cozinha nada, ele só manda.
#    
#    Ele não sabe buscar no banco de dados.
#    Ele não sabe conectar no Neo4j.
#    A função dele é mandar. Ele diz: "HybridRetriever, traga os dados sobre a pergunta X".
#    
#    FLUXO DE TRABALHO:
#    1. Limpeza de Ambiente (Silenciar logs desnecessários).
#    2. Agente RAG: Decide qual dataset usar com base na pergunta.
#    3. Hybrid Retriever: Busca dados no Vetor e no Grafo.
#    4. Augmentation/Generation: Monta o prompt com histórico e gera a resposta.
# ==============================================================================
# 📥 INPUTS:
#    - Pergunta hardcoded (nesta fase de testes) ou via input do terminal.
#
# 📤 OUTPUTS:
#    - Logs de execução no terminal (decisões do agente, status da busca).
#    - Resposta final gerada pela IA (texto natural).
# ==============================================================================

import os
import sys
import warnings
import time

# --- 0. CONFIGURAÇÃO DE AMBIENTE (SILENCIADOR) ---
# Objetivo: Manter o terminal limpo para focar nos logs do sistema.
# Deve ser executado antes de qualquer import do Google GenAI.
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["GRPC_VERBOSITY"] = "ERROR"
os.environ["GLOG_minloglevel"] = "2"

# --- IMPORTAÇÕES DO PROJETO ---
from dotenv import load_dotenv
from agentRAG.agenticRAG import AgentRAG      # O Gerente que decide o dataset
from hybrid_retriever import HybridRetriever  # O Buscador (Vetor + Grafo)
from augmentation import Memory               # A Memória de Curto Prazo
from graphRAG import generation               # O Gerador de Respostas

# Carrega variáveis de ambiente (.env) para acesso às chaves de API
load_dotenv()

if __name__ == "__main__":
    # ==========================================================================
    # 1. ENTRADA DE DADOS (Simulação)
    # ==========================================================================
    # Em produção, isso viria do Streamlit ou de uma API.
    pergunta = "O que o direito fala sobre abandono afetivo e quais as conexões disso?"
    
    print(f"❓ Pergunta: {pergunta}")
    print("-" * 40)

    # ==========================================================================
    # 2. ROTEAMENTO INTELIGENTE (Agente)
    # ==========================================================================
    # O "Chefe" pergunta ao Agente: "Essa pergunta é sobre o quê?"
    agente = AgentRAG()
    
    # O Agente consulta o RouterLLM e retorna o nome técnico da pasta (ex: 'direito_constitucional')
    dataset_escolhido = agente.determine_dataset(pergunta)
    
    print("-" * 40)

    # ==========================================================================
    # 3. RECUPERAÇÃO HÍBRIDA (Hybrid Retrieval)
    # ==========================================================================
    print(f"🔍 Iniciando Busca Híbrida no dataset '{dataset_escolhido}'...")
    
    # O "Chefe" contrata o Buscador e diz: "Busque apenas na pasta que o Agente mandou"
    # O argumento 'dataset_name' é crucial aqui para carregar o ChromaDB correto.
    retriever = HybridRetriever(dataset_name=dataset_escolhido)
    
    # O Buscador retorna um pacote com dados vetoriais e do grafo
    contexto_hibrido = retriever.search(query=pergunta)

    # ==========================================================================
    # 4. GERAÇÃO AUMENTADA (RAG) & MEMÓRIA
    # ==========================================================================
    # Identificador da sessão (para o Redis saber quem é o usuário)
    session_id = "usuario_teste_01"
    
    # Inicializa a memória
    memory = Memory(session_id=session_id)
    chat_history = memory.get_session_history()

    print("🍳 Cozinhando o prompt (Juntando Texto + Grafo + Histórico)...")
    
    # O módulo de geração pega tudo (pergunta + contexto + histórico) e cria a resposta
    resposta_final = generation.generate_answer(
        query=pergunta,
        context=contexto_hibrido,
        history=chat_history
    )

    # ==========================================================================
    # 5. SAÍDA DE DADOS (Output)
    # ==========================================================================
    print("\n" + "="*40)
    print("💬 RESPOSTA DO ASSISTENTE HÍBRIDO:")
    print("="*40)
    print(resposta_final)
    print("="*40)

    # Salva a interação no Redis para o futuro
    memory.add_user_message(pergunta)
    memory.add_ai_message(resposta_final)