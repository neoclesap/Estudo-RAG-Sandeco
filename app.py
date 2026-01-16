import streamlit as st
from retriever import Retriever
from augmentation import Augmentation
from generation import Generation

# Configuração da página
st.set_page_config(page_title="RAG Clássico", page_icon="📚", layout="wide")

st.title("📚 RAG Chat Assistant (Clássico)")
st.caption("Pergunte sobre seus documentos processados")

# --- Inicialização dos Sistemas (Com Cache) ---
@st.cache_resource
def get_systems():
    # ATENÇÃO: O nome da coleção deve bater com o semantic_encoder.py
    retriever_sys = Retriever(collection_name="documentos_rag")
    augmentation_sys = Augmentation()
    # Atualizado para a versão disponível na sua conta (2026)
    generation_sys = Generation(model="gemini-2.5-flash")
    # generation_sys = Generation(model="gemini-1.5-flash") # Usando modelo estável
    
    return retriever_sys, augmentation_sys, generation_sys

try:
    retriever, augmentation, generation = get_systems()
except Exception as e:
    st.error(f"Erro ao inicializar sistemas: {e}")
    st.stop()

# --- Interface do Chat ---

if "messages" not in st.session_state:
    st.session_state.messages = []

# Exibir histórico
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input do usuário
if query := st.chat_input("Digite sua pergunta sobre os documentos..."):
    # 1. Mostra a pergunta
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)
    
    # 2. Processa a resposta
    with st.chat_message("assistant"):
        # AJUSTE: Usamos st.spinner que é mais seguro que st.empty() para chat
        with st.spinner("Analisando documentos e gerando resposta..."):
            try:
                # Busca (R)
                search_results = retriever.search(query, n_results=5)
                
                if not search_results:
                    resposta_final = "Desculpe, não encontrei informações relevantes nos documentos para responder a isso."
                else:
                    # Gera Prompt (A)
                    prompt = augmentation.generate_prompt(query, search_results)
                    
                    # Gera Resposta (G)
                    resposta_final = generation.generate(prompt)

                # Mostra a resposta final
                st.markdown(resposta_final)
                
                # Mostra as fontes de forma discreta (se houver)
                if search_results:
                    with st.expander("📚 Ver fontes consultadas"):
                        for item in search_results:
                            # Tenta pegar o nome do arquivo, se não tiver usa 'Desconhecido'
                            fonte_nome = item.get('source', 'Arquivo').split('\\')[-1]
                            score = item.get('score', 0)
                            st.markdown(f"**📄 {fonte_nome}** (Relevância: {score:.4f})")
                            st.caption(f"...{item['text'][:200]}...")

                # Salva no histórico
                st.session_state.messages.append({"role": "assistant", "content": resposta_final})

            except Exception as e:
                st.error(f"Ocorreu um erro técnico: {str(e)}")