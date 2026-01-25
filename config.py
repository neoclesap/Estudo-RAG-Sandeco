# Nome do Arquivo: config.py
"""
OBJETIVO DO ARQUIVO:
Centralizar todas as configurações, caminhos de pastas, chaves de API
e parâmetros do sistema (como nome do modelo e tamanhos de chunk).
Serve para evitar "números mágicos" espalhados pelo código e facilitar
a troca de modelos ou pastas no futuro.
"""

import os
from dotenv import load_dotenv

# Carrega variáveis do arquivo .env (onde está sua senha)
load_dotenv()

# --- Configurações de API e Modelos ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-2.5-flash"  # Se quiser trocar para o Pro, mude apenas aqui!

# --- Caminhos de Pastas ---
CHROMA_DB_PATH = "./chroma_db"
DOCS_DIR = "./docs"

# --- Configurações do RAG (Indexação) ---
CHUNK_SIZE = 2000
OVERLAP_SIZE = 500

# --- Configurações de Datasets (Agente) ---
# Aqui definimos quais bases de conhecimento existem e suas regras.
# Isso facilita adicionar novos temas (ex: medicina, engenharia) sem mexer no código do agente.
DATASETS_INFO = [
    {
        "dataset": "synthetic_dataset", # Nome técnico da coleção no Chroma
        "description": "A construção, utilização ou detecção usando datasets sintéticos",
        "locale": "en"
    },
    {
        "dataset": "direito_constitucional", # Nome técnico da coleção no Chroma
        "description": "Se a consulta envolver direito, leis, processos, constituição ou jurisprudência",
        "locale": "pt-br"
    }
]