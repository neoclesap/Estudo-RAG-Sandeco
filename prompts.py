# Nome do Arquivo: prompts.py
"""
OBJETIVO DO ARQUIVO:
Armazenar todos os templates de texto (prompts) que são enviados para a LLM.
Mantendo-os aqui, o código Python fica mais limpo e fica fácil ajustar
a "personalidade" do agente sem risco de quebrar a lógica de programação.
"""

# Prompt usado pelo Augmentation para gerar a resposta final
# Ele recebe: contexto (chunks), histórico (memória) e a pergunta.
RAG_TEMPLATE = """
Responda em pt-br e em markdown.

<contexto>
{context}
</contexto>

<historico>
{history}
</historico>

<pergunta>
{question}
</pergunta>

Instruções:
1. Use o <contexto> para responder à <pergunta>.
2. Use o <historico> para resolver referências (ex: "ele", "isso").
3. Se a resposta não estiver no contexto, diga que não sabe.
"""

# Prompt usado pelo Agente Roteador para escolher o dataset
# Ele recebe a lista de datasets disponíveis e a pergunta do usuário.
ROUTER_TEMPLATE = """
Sua missão:
Com base na solicitação do usuário "{query}", escolha somente UM dataset mais apropriado da lista abaixo:

{datasets_description}

Eu quero como saída um JSON estrito com as seguintes chaves:
- dataset_name: (o nome técnico do dataset escolhido)
- locale: (o idioma do dataset)
- query: (A query do usuário traduzida para o locale do dataset escolhido)

IMPORTANTE:
Não adicione explicações. Não use blocos de código (```json). Apenas o JSON cru.
"""