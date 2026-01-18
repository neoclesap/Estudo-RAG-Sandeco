import streamlit as st
import time
from agentRAG.agenticRAG import AgentRAG
from retriever import Retriever
from augmentation import Augmentation
from generation import Generation

# --- CONFIGURAÇÃO DA PÁGINA ---
st.set_page_config(
    page_title="Jornada RAG - Assistente Jurídico",
    page_icon="⚖️",
    layout="centered"
)

# Cabeçalho
st.title("⚖️ Assistente Jurídico & Científico")
st.markdown("Faça perguntas sobre **Direito Constitucional** ou **Artigos Científicos**.")
st.divider()

# --- MEMÓRIA DA SESSÃO ---
# Inicializa a lista de mensagens se ela ainda não existir
if "messages" not in st.session_state:
    st.session_state.messages = []

# Exibe o histórico de mensagens anterior
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- INTERAÇÃO COM O USUÁRIO ---
if prompt := st.chat_input("Digite sua dúvida aqui..."):
    # 1. Exibe a pergunta do usuário na tela
    st.chat_message("user").markdown(prompt)
    # Salva no histórico
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 2. Inicia o processamento do Assistente
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        try:
            # --- PASSO 1: O CÉREBRO (AGENTE) ---
            # Usa o modelo padrão definido no seu arquivo atualizado (gemini-flash-latest)
            with st.status("🧠 Analisando sua pergunta...", expanded=True) as status:
                st.write("Consultando o Agente RAG...")
                
                agente = AgentRAG() 
                decisao = agente.query(prompt)
                
                dataset_escolhido = decisao['dataset_name']
                motivo = decisao['reasoning']
                
                status.write(f"🎯 **Decisão:** {dataset_escolhido}")
                status.write(f"📝 **Motivo:** {motivo}")
                status.update(label="Classificação concluída!", state="complete", expanded=False)

            # --- PASSO 2: A BUSCA (RETRIEVER) ---
            with st.status(f"🔍 Buscando documentos em '{dataset_escolhido}'...", expanded=True) as status:
                retriever = Retriever()
                # Buscamos 3 chunks para manter o payload leve
                chunks = retriever.search(prompt, collection_name=dataset_escolhido, n_results=3)
                
                if not chunks:
                    status.update(label="Nenhum documento encontrado!", state="error")
                    st.error(f"Não encontrei informações sobre isso na base de {dataset_escolhido}.")
                    st.stop() # Para a execução aqui
                
                status.write(f"✅ Encontrados {len(chunks)} trechos relevantes.")
                status.update(label="Busca concluída!", state="complete", expanded=False)

            # --- PASSO 3: A RESPOSTA (GERAÇÃO) ---
            with st.spinner("🤖 Gerando resposta final..."):
                # Prepara o prompt
                textos = [c['text'] for c in chunks]
                augmentation = Augmentation()
                prompt_final = augmentation.generate_prompt(prompt, textos)
                
                # Gera a resposta usando o modelo padrão (gemini-flash-latest)
                generation = Generation()
                resposta = generation.generate(prompt_final)
                
                # Exibe a resposta
                message_placeholder.markdown(resposta)
                full_response = resposta

        except Exception as e:
            st.error(f"Ocorreu um erro técnico: {e}")
            full_response = f"Erro: {e}"

    # Salva a resposta final no histórico
    st.session_state.messages.append({"role": "assistant", "content": full_response})