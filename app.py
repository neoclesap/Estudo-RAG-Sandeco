import streamlit as st
from retriever import Retriever
from augmentation import Augmentation
from generation import Generation
from agentRAG.agenticRAGOpenAI import AgentRAGOpenAI

st.set_page_config(page_title="RAG Chat", page_icon="🤖")
st.title("🤖 AgenticRAG (Com Memória Redis)")

# Define um ID fixo para teste (no futuro pode ser dinâmico por usuário)
TALK_ID = "sessao-usuario-01"

if "messages" not in st.session_state:
    st.session_state.messages = []

# Exibe histórico visual (Streamlit)
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Sua pergunta..."):
    # 1. Atualiza visual do usuário
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    with st.chat_message("assistant"):
        status = st.status("🧠 Processando...", expanded=True)
        
        try:
            # --- AGENTE (Decisão) ---
            status.write("🤔 Decidindo base de conhecimento...")
            agent = AgentRAGOpenAI()
            # O Agente também poderia usar o Redis, mas por enquanto vamos manter simples
            dataset_info = agent.query(prompt)
            dataset_name = dataset_info.get('dataset_name')
            final_query = dataset_info.get('query', prompt)
            
            status.write(f"📂 Dataset: **{dataset_name}**")
            status.write(f"🎯 Query: *{final_query}*")

            # --- RETRIEVER (Busca) ---
            status.write("🔍 Buscando fatos...")
            retriever = Retriever(collection_name=dataset_name)
            chunks = retriever.search(final_query, n_results=5)
            
            # --- AUGMENTATION (Contexto + Memória Redis) ---
            # Aqui está a mágica: Instanciamos com o ID da sessão
            augmentation = Augmentation(talk_id=TALK_ID)
            
            # O generate_prompt agora vai lá no Redis buscar o histórico sozinho!
            prompt_rag = augmentation.generate_prompt(final_query, chunks)

            # --- GENERATION (Resposta) ---
            status.write("💡 Escrevendo resposta...")
            generation = Generation()
            response = generation.generate(prompt_rag)

            # --- SALVAR MEMÓRIA (Persistência) ---
            # Salvamos explicitamente no Redis após o sucesso
            augmentation.add_memory(prompt, response)

            status.update(label="Concluído!", state="complete", expanded=False)
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
            
        except Exception as e:
            status.update(label="Erro no sistema", state="error")
            st.error(f"Detalhes: {e}")