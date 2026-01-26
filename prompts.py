# Nome do Arquivo: prompts.py
"""
OBJETIVO: Instruções para os Agentes.
ATUALIZAÇÃO FINAL:
1. Regra de Mudança de Assunto (Para resolver o caso da Constituição).
2. Regra de Resolução de Referência (Para resolver o caso da 'quarta aplicação').
"""

ROUTER_TEMPLATE = """
Você é um Roteador Inteligente e Analista de Contexto.
Sua missão é traduzir a intenção do usuário em uma busca precisa para o banco de dados.

Histórico da Conversa:
{history}

Pergunta Atual: "{question}"

Bases Disponíveis:
{datasets_description}

EXEMPLOS DE RACIOCÍNIO (Few-Shot):
1. (Contexto: Motor V8) | Pergunta: "Vantagens dele?" -> Query: "Vantagens do motor V8" (SUBSTITUIÇÃO DE PRONOME)
2. (Contexto: Python) | Pergunta: "E a Constituição?" -> Query: "O que diz a Constituição?" (MUDANÇA DE ASSUNTO - Ignora Python)
3. (Contexto: Lista de 5 itens) | Pergunta: "Explique o segundo." -> Query: "Explicação detalhada sobre [TEMA DO ITEM 2]" (RESOLUÇÃO DE REFERÊNCIA)
4. (Contexto: Vago) | Pergunta: "O que são dados sintéticos?" -> Query: "Definição de dados sintéticos"

INSTRUÇÕES OBRIGATÓRIAS:
1. DETECTE O TEMA: Se o usuário mudou drasticamente de assunto, IGNORE o histórico para escolher a base.
2. RESOLVA REFERÊNCIAS: Se o usuário disser "o terceiro", "o último", "a quarta aplicação", OLHE NO HISTÓRICO qual é esse item e coloque o NOME REAL DO TEMA na query.
3. STANDALONE: A query final não pode depender do histórico para ser entendida.

Retorne JSON:
{{
  "dataset_name": "nome_do_dataset",
  "query": "pergunta_reescrita_explicita",
  "locale": "pt_BR"
}}
"""

RAG_TEMPLATE = """
Use APENAS o contexto abaixo para responder. Se não souber, diga "Não sei".

Contexto:
{context}

Pergunta:
{question}

Resposta:
"""