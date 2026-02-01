# 📂 CONTEXTO DO PROJETO: RAG BLINDADO v2.0
> ESTE ARQUIVO SERVE COMO MEMÓRIA PARA O ASSISTENTE DE IA DESTA IDE.

## 1. O Que É Este Projeto?
Um sistema de **RAG (Retrieval-Augmented Generation)** robusto para análise de documentos PDF.
O objetivo é permitir chat com documentos técnicos, com foco em redundância e precisão.

## 2. Arquitetura Atual ("Quem chama Quem")
O sistema foi refatorado para ser modular. Não existe mais "código espaguete".
- **`app.py` (Orquestrador):** Interface Streamlit. Decide qual motor usar, mas não contém lógica de negócios.
- **`agentRAG/` (Cérebro):** Pasta contendo a lógica de decisão.
    - O sistema possui **Redundância Automática (Failover)**: Se o Gemini falhar, o sistema oferece troca para OpenAI (e vice-versa).
- **`retriever.py`:** Responsável apenas por buscar chunks no ChromaDB.
- **`generation.py`:** Responsável apenas por gerar texto final (LLM).
- **`prompts.py`:** Contém todos os templates de texto (System Prompts).
- **`read_files.py`:** Script offline de ingestão/indexação de PDFs.

## 3. Infraestrutura e Dependências
- **Gerenciador de Pacotes:** `uv` (Substituto moderno do pip).
- **Arquivos Críticos:**
    - `pyproject.toml` e `uv.lock`: Definem as versões exatas.
    - `.env`: Contém as chaves de API (NUNCA deve ser commitado).
- **Banco de Dados:** ChromaDB (Local/Persistente).

## 4. Estado Atual e Regras
- O projeto está **estável** e salvo no Git (Branch: `rag-refactored`).
- **Regra de Ouro:** Qualquer alteração em lógica de prompt deve ser feita em `prompts.py`, nunca direto no código Python.
- **Regra de Expansão:** Para adicionar um novo LLM (ex: Claude), deve-se criar `generationClaude.py` implementando a interface padrão, e não alterar o `app.py` excessivamente.

## 5. Próximos Passos (Roadmap)
- Manter o código limpo.
- Utilizar os recursos nativos desta IDE para refatoração e melhoria de performance.
- Não há planos imediatos de migração para serviços externos de prompt (AI Studio); o foco é desenvolvimento via código (SDK).

## 6.  ⚠️ DIRETRIZ DE IDIOMA
VOCÊ DEVE RESPONDER, EXPLICAR E COMENTAR O CÓDIGO SEMPRE EM PORTUGUÊS DO BRASIL (PT-BR).
MESMO QUE A INTERFACE ESTEJA EM INGLÊS, SUA INTERAÇÃO COMIGO É EM PORTUGUÊS.