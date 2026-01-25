# Nome do Arquivo: app.py
"""
OBJETIVO:
Interface Gráfica (Frontend) feita em Streamlit.
Este é o Maestro. Ele não sabe "como" buscar ou gerar,
mas ele sabe "quem" chamar e em "qual ordem".
"""

import streamlit as st
import config  # <--- O Gerente agora tem o Manual de Normas da empresa
from retriever import Retriever
from augmentation import Augmentation
from generation import Generation
# Importamos o nosso Porteiro Inteligente (Versão Gemini)
from agentRAG.agenticRAGemini import AgentRAGemini

# 1. Configuração da página (Lê o título do sistema)
st.set_page_config(page_title="RAG Refatorado", page_icon="🤖")
st.title(f"🤖 RAG Agentic (Versão Refatorada)")

# Define um ID para a conversa (Isso permite que o Redis saiba quem é você)
# No futuro, isso pode ser o login do usuário.
TALK_ID = "sessao-usuario-refatorado"

# 2. Configura a Memória Visual (O que aparece na tela do chat)
if "messages" not in st.session_state:
    st.session_state.messages = []

# Redesenha as mensagens antigas se a página recarregar
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 3. Captura a nova pergunta do usuário
if prompt := st.chat_input("Sua pergunta..."):
    
    # Adiciona a pergunta do usuário na tela imediatamente
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # 4. Começa o trabalho da equipe (Backend)
    with st.chat_message("assistant"):
        # Cria um container de status para o usuário ver o progresso
        status = st.status("🧠 Processando Inteligência...", expanded=True)
        
        try:
            # --- ETAPA 1: O PORTEIRO (Agente) ---
            status.write("🤔 Agente: Analisando intenção e escolhendo base...")
            agent = AgentRAGemini()
            # O agente decide qual pasta usar e traduz a pergunta se precisar
            decision = agent.query(prompt)
            
            dataset = decision.get('dataset_name')
            translated_query = decision.get('query')
            
            status.write(f"📂 Decisão: Usar base **{dataset}**")
            
            # --- ETAPA 2: O BIBLIOTECÁRIO (Retriever) ---
            status.write("🔍 Retriever: Lendo documentos...")
            # O Retriever é chamado para a sala específica que o Agente mandou
            retriever = Retriever(collection_name=dataset)
            chunks = retriever.search(translated_query, n_results=5)
            
            if not chunks:
                status.write("⚠️ Nenhum documento relevante encontrado.")
            
            # --- ETAPA 3: O CHEF DE COZINHA (Augmentation) ---
            # Ele pega os documentos + memória + pergunta e monta o prompt
            augmentation = Augmentation(talk_id=TALK_ID)
            final_prompt = augmentation.generate_prompt(translated_query, chunks)
            
            # --- ETAPA 4: O ESCRITOR (Generation) ---
            status.write("💡 Generation: Escrevendo resposta...")
            generation = Generation()
            response = generation.generate(final_prompt)
            
            # --- ETAPA 5: O ARQUIVISTA (Memória) ---
            # Salva o que aconteceu no Redis para o futuro
            augmentation.add_memory(prompt, response)

            # Finalização: Fecha o status e mostra a resposta
            status.update(label="Resposta Pronta!", state="complete", expanded=False)
            st.markdown(response)
            
            # Adiciona a resposta na memória visual da tela
            st.session_state.messages.append({"role": "assistant", "content": response})
            
        except Exception as e:
            # Se qualquer funcionário falhar, o Gerente avisa o usuário com elegância
            status.update(label="Erro Crítico", state="error")
            st.error(f"Ocorreu um erro no sistema: {e}")
            print(f"Erro detalhado no terminal: {e}")