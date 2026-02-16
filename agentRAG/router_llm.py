# ==============================================================================
# 📂 NOME DO ARQUIVO: agentRAG/router_llm.py   (O Roteador, o sommelier)
# ==============================================================================
# 🎯 OBJETIVO:
#    Atuar como o "Porteiro Inteligente" ou "Telefonista" do sistema.
#    Ele recebe a pergunta do usuário e decide para qual departamento (Dataset)
#    ela deve ser encaminhada.
#
#    LÓGICA DE TRABALHO:
#    1. Analisa a pergunta semanticamente.
#    2. Tenta usar o Google Gemini (Rápido/Barato).
#    3. Se o Gemini falhar, usa a OpenAI (Plano B / Robusto).
#    4. Retorna a decisão formatada para o Gerente.
# 
# 
#    ROTEADOR DE LLM (COM FAILOVER).
#    Esta classe é responsável por tomar decisões inteligentes.
#    1. Tenta usar Google Gemini (Mais rápido/barato).
#    2. Se falhar, usa OpenAI (Backup robusto).
#    3. Se tudo falhar, retorna um padrão seguro. 
#    Ele analisa o pedido. "O cliente quer vinho tinto ou branco?" 
#    (A pergunta é sobre Direito ou sobre Dados Sintéticos?). Ele decide qual "adega" (Dataset) abrir.
# ==============================================================================
# 📥 INPUTS (Entrada):
#    - question (str): A pergunta feita pelo usuário. 
#      Ex: "O que é habeas corpus?"
#
# 📤 OUTPUTS (Saída):
#    - dict (JSON): Um dicionário contendo a decisão tomada.
#      Ex: {
#            "dataset_name": "direito_constitucional", 
#            "reasoning": "A pergunta trata de garantia fundamental."
#          }
# ==============================================================================

import os
import json
import sys
from dotenv import load_dotenv

# Importações das Inteligências Artificiais (Os "Cérebros" que tomam a decisão)
import google.generativeai as genai
from openai import OpenAI

# Garante que o Python encontre o arquivo config.py na raiz, se necessário
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import config
except ImportError:
    config = None

load_dotenv()

class RouterLLM:
    def __init__(self):
        """
        Prepara as conexões com as IAs (Gemini e OpenAI) ao iniciar.
        """
        # --- CONFIGURAÇÃO 1: GEMINI (Prioridade) ---
        self.gemini_key = os.getenv("GEMINI_API_KEY")
        # Se tiver config extra, usa ele
        if config and hasattr(config, "GEMINI_API_KEY") and config.GEMINI_API_KEY:
            self.gemini_key = config.GEMINI_API_KEY
            
        if self.gemini_key:
            try:
                genai.configure(api_key=self.gemini_key)
                # Define o modelo 'flash' que é rápido para tarefas simples de classificação
                self.gemini_model = genai.GenerativeModel('gemini-1.5-flash-latest')
            except Exception as e:
                print(f"⚠️ Erro ao configurar Gemini no Router: {e}")
                self.gemini_model = None
        else:
            self.gemini_model = None

        # --- CONFIGURAÇÃO 2: OPENAI (Reserva de Emergência) ---
        self.openai_key = os.getenv("OPENAI_API_KEY")
        if config and hasattr(config, "OPENAI_API_KEY") and config.OPENAI_API_KEY:
            self.openai_key = config.OPENAI_API_KEY
            
        if self.openai_key:
            try:
                self.openai_client = OpenAI(api_key=self.openai_key)
            except Exception as e:
                print(f"⚠️ Erro ao configurar OpenAI no Router: {e}")
                self.openai_client = None
        else:
            self.openai_client = None

    def query(self, question: str):
        """
        Recebe a pergunta e consulta as IAs para saber qual pasta abrir.
        """
        # Instruções para a IA saber como escolher
        datasets_info = """
        1. 'synthetic_dataset': Use para perguntas sobre tecnologia, dados, IA, 
           ou assuntos genéricos não jurídicos.
           
        2. 'direito_constitucional': Use SOMENTE para perguntas sobre leis, 
           Constituição, direitos, STF ou processos jurídicos.
        """

        prompt_text = f"""
        Você é um Roteador Semântico. Classifique a pergunta do usuário.
        
        OPÇÕES DE DATASETS:
        {datasets_info}

        PERGUNTA DO USUÁRIO: "{question}"

        REGRAS OBRIGATÓRIAS:
        1. Responda APENAS um JSON válido.
        2. Formato: {{"dataset_name": "NOME_DA_OPCAO", "reasoning": "EXPLICAÇÃO_CURTA"}}
        3. Se estiver na dúvida, escolha 'synthetic_dataset'.
        """

        # --- TENTATIVA 1: GEMINI ---
        if self.gemini_model:
            try:
                response = self.gemini_model.generate_content(
                    prompt_text, 
                    generation_config={"temperature": 0.0, "response_mime_type": "application/json"}
                )
                return self._clean_json(response.text)
            except Exception as e:
                print(f"⚠️ Falha no Gemini (Router): {e}")
                print("🔄 Alternando para OpenAI...")

        # --- TENTATIVA 2: OPENAI (Só executa se o Gemini falhar) ---
        if self.openai_client:
            try:
                response = self.openai_client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "You are a JSON router helper. Output JSON only."},
                        {"role": "user", "content": prompt_text}
                    ],
                    temperature=0.0
                )
                return self._clean_json(response.choices[0].message.content)
            except Exception as e:
                print(f"⚠️ Falha na OpenAI (Router): {e}")

        # --- TENTATIVA 3: FALHA TOTAL (Segurança) ---
        print("❌ Todos os agentes falharam. Usando dataset padrão.")
        return {
            "dataset_name": "synthetic_dataset", 
            "reasoning": "Falha crítica nos serviços de IA."
        }

    def _clean_json(self, text):
        """
        Limpa a resposta da IA para garantir que seja um dicionário Python válido.
        Às vezes a IA coloca ```json no começo, e isso quebra o código se não limpar.
        """
        try:
            text = text.strip()
            # Remove formatação Markdown se houver
            if text.startswith("```json"): text = text[7:]
            if text.startswith("```"): text = text[3:]
            if text.endswith("```"): text = text[:-3]
            return json.loads(text)
        except json.JSONDecodeError:
            print(f"⚠️ Erro ao decodificar JSON do Router: {text}")
            return {"dataset_name": "synthetic_dataset", "reasoning": "Erro de formato JSON"}