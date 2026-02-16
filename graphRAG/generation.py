# ==============================================================================
# 📂 NOME DO ARQUIVO: graphRAG/generation.py   (O Chef de Cozinha)
# ==============================================================================
# 🎯 OBJETIVO:
#    Atuar como a camada de inteligência (LLM) final do sistema RAG Híbrido.
#    Este arquivo é o responsável por:
#     1. Receber os ingredientes: Pergunta + Contexto Vetorial + Resumos do Grafo.
#     2. Consultar o histórico: Para manter a coerência da conversa (Memória).
#     3. Montar o Caldeirão (Prompt): Unir tudo em uma instrução clara para a IA.
#     4. Cozinhar (Executar): Enviar para o Gemini ou GPT com failover automático.
#
#    ESTRUTURA TÉCNICA:
#    - Classe GenerationService: Contém a lógica de conexão e montagem de prompt.
#    - Função generate_answer: A "Ponte" (Interface) que o main_busca.py acessa.
#
#    NOTAS DE ESTABILIDADE (CORREÇÃO DE "PATINAÇÃO"):
#    - Sistema de Tentativas: Testa vários nomes de modelos Gemini (bypass do erro 404).
#    - Temperatura Zero: Força a IA a ser menos "criativa" e mais factual (Clean).
#    - Integração de Memória: O histórico é incluído no prompt para garantir contexto.
#
# 📥 INPUTS (Entradas):
#    - query (str): A pergunta atual do usuário.
#    - context (dict): Dados vindos do 'hybrid_retriever' (vetores e comunidades).
#    - history (list): Lista de mensagens anteriores vindas do 'augmentation'.
#
# 📤 OUTPUTS (Saídas):
#    - str: A resposta final, objetiva e fundamentada, pronta para o usuário.
# ==============================================================================

import os
import sys
import google.generativeai as genai
from openai import OpenAI
from dotenv import load_dotenv

# --- Configuração de Caminhos ---
# Garante que o Python encontre o config.py na raiz do projeto
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import config
except ImportError:
    config = None

load_dotenv()

class GenerationService:
    def __init__(self):
        """
        Prepara as conexões com as APIs de inteligência.
        Não fixa um modelo único para permitir o sistema de tentativas automáticas.
        """
        self.openai_client = None
        self._setup_clients()

    def _setup_clients(self):
        """
        Inicializa Gemini e OpenAI para suporte a failover automático.
        """
        # Configuração Google Gemini
        gemini_key = os.getenv("GEMINI_API_KEY")
        if gemini_key:
            genai.configure(api_key=gemini_key)
        
        # Configuração OpenAI GPT
        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key:
            self.openai_client = OpenAI(api_key=openai_key)

    def generate_answer(self, query: str, context: dict, history: list) -> str:
        """
        Transforma os dados brutos numa resposta limpa, curta e direta.
        """
        # 1. Extração dos dados recuperados pelo Hybrid Retriever
        vetores = context.get("vector_results", [])
        comunidades = context.get("graph_results", [])

        # 2. Formatação do Histórico (Memória de Curto Prazo)
        string_historico = ""
        if history:
            string_historico = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in history[-2:]])

        # 3. Montagem do Prompt "ULTRA-CLEAN" (Ordens rígidas de formato)
        prompt_final = f"""
        Você é um Assistente Jurídico de alta precisão. 
        Sua tarefa é responder à PERGUNTA DO USUÁRIO usando apenas o CONTEXTO fornecido.

        --- REGRAS DE OURO (RESPOSTA CLEAN) ---
        - NÃO use introduções como "De acordo com o texto" ou "O direito fala".
        - NÃO use saudações, conclusões ou resumos.
        - SEJA DIRETO: Responda apenas o fato solicitado em no máximo 2 frases.
        - Se não houver dados no contexto, diga: "Informação não localizada na base".

        --- MEMÓRIA DA CONVERSA ---
        {string_historico if string_historico else "Início da interação."}

        --- CONTEXTO PARA CONSULTA ---
        {chr(10).join(vetores) if vetores else "Sem detalhes específicos."}
        {chr(10).join(comunidades) if comunidades else ""}

        PERGUNTA: {query}
        RESPOSTA CURTA (Em Português):
        """

        # 4. Execução com o sistema de tentativas para evitar erros de conexão
        return self._execute_with_failover(prompt_final)

    def _execute_with_failover(self, prompt: str) -> str:
        """
        Tenta vários nomes de modelos Gemini para contornar o Erro 404.
        Se todos falharem, utiliza a OpenAI como motor de reserva.
        """
        # Lista de nomes que a API do Google costuma aceitar conforme a versão
        modelos_gemini = ["gemini-1.5-flash", "models/gemini-1.5-flash", "gemini-1.5-flash-latest", "gemini-pro"]
        
        for nome_modelo in modelos_gemini:
            try:
                model = genai.GenerativeModel(nome_modelo)
                # temperature=0.0 garante que a resposta seja factual e não "inventada"
                response = model.generate_content(prompt, generation_config={"temperature": 0.0})
                if response and response.text:
                    return response.text.strip()
            except Exception:
                # Se este nome de modelo falhar, tenta o próximo da lista silenciosamente
                continue

        # Se chegar aqui, todos os nomes do Gemini falharam
        print("⚠️ Todos os nomes do Gemini falharam (404). Acionando motor reserva OpenAI...")

        # --- TENTATIVA NA OPENAI ---
        if self.openai_client:
            try:
                response = self.openai_client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                print(f"❌ Falha crítica em todos os motores: {e}")
        
        return "Erro técnico: Não foi possível processar a resposta."

# ==============================================================================
# 🚪 INTERFACE DE ACESSO (A PONTE PARA O MAIN_BUSCA)
# ==============================================================================
# Criamos a instância do serviço (Singleton) para uso em todo o sistema.
_chef_instanciado = GenerationService()

def generate_answer(query: str, context: dict, history: list) -> str:
    """
    Função 'ponte' utilizada pelo main_busca.py para gerar a resposta final.
    """
    return _chef_instanciado.generate_answer(query, context, history)
    