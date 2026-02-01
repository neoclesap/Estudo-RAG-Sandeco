# Nome do Arquivo: app.py
import streamlit as st
import time
import config
from retriever import Retriever
from augmentation import Augmentation
from generation import Generation
from generationOpenAI import GenerationOpenAI
from agentRAG.agentRAGemini import AgentRAGemini
from agentRAG.agentRAGOpenAI import AgentRAGOpenAI

st.set_page_config(page_title="RAG Multi-LLM", page_icon="🛡️")
st.title(f"🛡️ RAG (Multi-Provedor)")
TALK_ID = "sessao-final"

def obter_motores(provider_name):
    if provider_name == "gemini": return AgentRAGemini(), Generation()
    elif provider_name == "openai": return AgentRAGOpenAI(), GenerationOpenAI()
    else: raise ValueError(f"Provedor desconhecido: {provider_name}")

if "provider" not in st.session_state: st.session_state.provider = "gemini"
if "messages" not in st.session_state: st.session_state.messages = []
if "last_error" not in st.session_state: st.session_state.last_error = None
if "last_prompt" not in st.session_state: st.session_state.last_prompt = None
if "trigger_retry" not in st.session_state: st.session_state.trigger_retry = False

# --- PAINEL DE ERRO LIMPO ---
if st.session_state.last_error:
    # Apenas um aviso amarelo elegante
    st.warning(f"⚠️ O provedor **{st.session_state.provider.upper()}** encontrou uma instabilidade.")
    
    col1, col2 = st.columns(2)
    if st.session_state.provider == "gemini":
        # Botão de destaque para a solução recomendada
        if col1.button("🔄 Mudar para OpenAI", type="primary"):
            st.session_state.provider = "openai"
            st.session_state.last_error = None
            st.session_state.trigger_retry = True
            st.rerun()
    else:
        if col1.button("🔙 Voltar para Gemini", type="primary"):
            st.session_state.provider = "gemini"
            st.session_state.last_error = None
            st.session_state.trigger_retry = True
            st.rerun()
            
    if col2.button("🗑️ Tentar Novamente"):
        st.session_state.last_error = None
        st.rerun()

# --- STATUS ---
if not st.session_state.last_error:
    st.caption(f"Operando com: **{st.session_state.provider.upper()}**")

# --- HISTÓRICO ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- PROCESSAMENTO ---
prompt_usuario = st.chat_input("Sua pergunta...")
prompt_processar = None

if prompt_usuario:
    prompt_processar = prompt_usuario
    st.session_state.last_prompt = prompt_usuario
elif st.session_state.trigger_retry and st.session_state.last_prompt:
    prompt_processar = st.session_state.last_prompt
    st.session_state.trigger_retry = False

if prompt_processar:
    if prompt_usuario:
        st.session_state.messages.append({"role": "user", "content": prompt_processar})
        with st.chat_message("user"): st.markdown(prompt_processar)
    
    with st.chat_message("assistant"):
        status = st.status(f"🧠 Processando...", expanded=True)
        response = None
        try:
            agent, generator = obter_motores(st.session_state.provider)
            
            # Agente Inteligente (Usa histórico)
            decision = agent.query(prompt_processar, st.session_state.messages)
            query_rag = decision['query']
            dataset = decision['dataset_name']
            
            if query_rag.lower() != prompt_processar.lower():
                 status.write(f"📝 Ajuste de Contexto: '{query_rag}'")

            status.write(f"📂 Base: {dataset}")
            
            aug = Augmentation(talk_id=TALK_ID)

            if dataset == "general_knowledge":
                # Fluxo de Conhecimento Geral (Sem Busca Vetorial)
                status.write("🧠 Modo: Conhecimento Geral")
                final_prompt = aug.generate_general_prompt(query_rag)
            else:
                # Fluxo RAG Padrão
                retriever = Retriever(collection_name=dataset)
                chunks = retriever.search(query_rag, n_results=5)
                final_prompt = aug.generate_prompt(query_rag, chunks)
            
            response = generator.generate(final_prompt)
            aug.add_memory(prompt_processar, response)
            status.update(label="Pronto!", state="complete", expanded=False)
            
        except Exception as e:
            status.update(label="Erro", state="error", expanded=False)
            print(f"❌ ERRO TÉCNICO: {e}") # Log só no terminal
            st.session_state.last_error = str(e)
            time.sleep(1)
            st.rerun()

        if response:
            st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})