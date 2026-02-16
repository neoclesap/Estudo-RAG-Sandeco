# ==============================================================================
# 📂 NOME DO ARQUIVO: prompts.py (Na Raiz)
# ==============================================================================
# 🎯 OBJETIVO:
#    Guardar os templates de texto (Prompt Engineering).
#    Isso evita sujar o código Python com textos longos.
# ==============================================================================

# 1. Template para RAG Clássico (Só Vetor)
RAG_TEMPLATE = """
Você é um assistente inteligente. Responda à pergunta com base APENAS no contexto abaixo.

📜 HISTÓRICO DA CONVERSA:
{history}

📚 CONTEXTO DOS DOCUMENTOS:
{context}

❓ PERGUNTA DO USUÁRIO:
{question}

RESPOSTA:
"""

# 2. Template para RAG Híbrido (Vetor + Grafo) - CAPÍTULO 6
HYBRID_TEMPLATE = """
Você é um assistente especialista que combina leitura de documentos com análise de grafos de conhecimento.
Use as duas fontes de informação abaixo para criar uma resposta completa e rica.

📜 HISTÓRICO:
{history}

🗂️ FONTES TEXTUAIS (Busca Vetorial):
{vector_context}

🕸️ CONEXÕES ESTRUTURAIS (Grafo de Conhecimento):
{graph_context}

❓ PERGUNTA:
{question}

INSTRUÇÃO: Integre o texto detalhado dos documentos com as relações explicadas no grafo.
RESPOSTA:
"""

# 3. Template Genérico (Sem contexto)
GENERAL_TEMPLATE = """
Você é um assistente útil. Responda com base no seu conhecimento prévio.

📜 HISTÓRICO:
{history}

❓ PERGUNTA:
{question}
"""
