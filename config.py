# Nome do Arquivo: config.py
"""
OBJETIVO DO ARQUIVO:
Centralizar configurações.
ESTRUTURA: Preparado para múltiplos provedores (Gemini, OpenAI, etc).
"""

import os
from dotenv import load_dotenv

# Carrega variáveis do arquivo .env
load_dotenv()

# --- 1. Configurações de Provedores de LLM (Genérico) ---

# Provedor A: Google Gemini (Padrão)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL_NAME = "gemini-2.5-flash"

# Provedor B: OpenAI (Redundância)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL_NAME = "gpt-4o-mini" # Modelo rápido e econômico

# Provedor C: Anthropic (Exemplo Futuro - Deixe comentado)
# ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
# ANTHROPIC_MODEL_NAME = "claude-3-haiku"

# --- 2. Caminhos de Pastas ---
CHROMA_DB_PATH = "./chroma_db"
DOCS_DIR = "./docs"

# --- 3. Configurações do RAG (Indexação) ---
CHUNK_SIZE = 2000
OVERLAP_SIZE = 500

# --- 4. Configurações de Datasets (Salas do Prédio) ---
DATASETS_INFO = [
    {
        "dataset": "synthetic_dataset",
        "description": "A construção, utilização ou detecção usando datasets sintéticos",
        "locale": "en"
    },
    {
        "dataset": "direito_constitucional",
        "description": "Se a consulta envolver direito, leis, processos, constituição ou jurisprudência",
        "locale": "pt-br"
    }
]