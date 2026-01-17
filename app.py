import streamlit as st
import uuid
from retriever import Retriever
from augmentation import Augmentation
from generation import Generation

# Configuração da página (Título e Ícone)
st.set_page_config(page_title="RAG com Memória", page_icon="🧠", layout="wide")

st.title("🧠 RAG com Memória (Sandeco + Redis)")
st.caption("Arquitetura do Capítulo 3: Persistência de dados com Docker/Redis")

# --- 1. Gestão da Sessão (TALK_ID) ---
# O Streamlit roda o código todo a cada clique. Precisamos "lembrar" quem é o usuário.
if "talk_id" not in st.session_state:
    # Cria um ID único para essa sessão (ex: user_a1b2c3)
    st.session_state.talk_id = f"user_{str(uuid.uuid4())[:6]}"

# Mostra o ID na barra lateral (útil para debug)
st.sidebar.info(f"🆔 ID da Sessão:\n{st.session_state.talk_id}")

# Botão para limpar a memória do Redis
if st.sidebar.button("🗑️ Limpar Memória"):
    # Cria uma instância temporária só para apagar
    temp_aug = Augmentation(st.session_state.talk_id)
    temp_aug.memory.delete_conversation(st.session_state.talk_id)
    st.success("Memória apagada!")
    st.rerun() # Recarrega a página

# --- 2. Inicialização dos Sistemas (Cache) ---
# Usamos @st.cache_resource para não recarregar o modelo/banco a cada clique
@st.cache_resource
def get_systems():
    # Inicializa o Retriever com a coleção criada no Cap. 2
    # Nota: Se sua coleção tiver outro nome, ajuste aqui (ex: "synthetic_dataset_papers")
    retriever = Retriever(collection_name="documentos_rag") 
    
    # Inicializa o Generation com o Gemini
    generation = Generation(model="gemini-2.5-flash")
    
    return retriever, generation

try:
    retriever_sys, generation_sys = get_systems()
    
    # O Augmentation precisa ser recriado sempre para pegar o talk_id atual
    augmentation_sys = Augmentation(talk_id=st.session_state.talk_id)

except Exception as e:
    st.error(f"❌ Erro ao iniciar sistemas: {e}")
    st.info("Dica: Verifique se o Docker está rodando com 'docker-compose up -d'")
    st.stop()

# --- 3. Exibir Histórico (Lê do Redis) ---
# Recupera o histórico direto do Redis através da classe Augmentation
historico = augmentation_sys.memory.get_conversation(st.session_state.talk_id)

if historico:
    # O Redis salva [Nova, Antiga...]. Invertemos [::-1] para mostrar [Antiga -> Nova]
    for msg in historico[::-1]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# --- 4. Chat e Processamento ---
if query := st.chat_input("Pergunte algo... (Ex: O que é dataset sintético?)"):
    
    # A. Mostra a pergunta do usuário na hora
    with st.chat_message("user"):
        st.markdown(query)

    # B. Processamento do RAG
    with st.chat_message("assistant"):
        with st.spinner("Pensando com memória..."):
            try:
                # PASSO 1: Busca (Retriever)
                chunks = retriever_sys.search(query, n_results=5)
                
                # PASSO 2: Prompt com Contexto + Memória (Augmentation)
                # O augmentation_sys já vai no Redis buscar o histórico automaticamente
                prompt = augmentation_sys.generate_prompt(query, chunks)
                
                # PASSO 3: Geração (Generation)
                resposta = generation_sys.generate(prompt)
                
                # PASSO 4: Salvar na Memória (Augmentation) [Página 59 do Livro]
                augmentation_sys.add_memory(query, resposta)
                
                # Mostra a resposta
                st.markdown(resposta)
                
                # Mostra as fontes (opcional, mas didático)
                if chunks:
                    with st.expander("📚 Fontes consultadas (Chunks)"):
                        for item in chunks:
                            fonte = item.get('source', 'Desconhecido')
                            st.caption(f"📄 {fonte}")
                            
            except Exception as e:
                st.error(f"Erro no processamento: {e}")