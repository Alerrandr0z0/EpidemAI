"""
MONTAGEM DE CONTEXTO PARA O LLM
================================
Regra dura do §7.1 do plano: *"o LLM nunca produz um número que não veio de
uma tool"*. Aqui só entra texto documental, e cada bloco carrega a citação
(guia, seção) para que a resposta seja auditável — requisito do RNF10.

O selo epistêmico é atribuído aqui, não pelo modelo:

  DOCUMENTAL ....... veio do corpus, com citação. NUNCA contém número do banco.
  SEM RESPOSTA ..... a recuperação não achou nada acima do limiar (RN06).
"""
from __future__ import annotations

from dataclasses import dataclass

from .retrieval import SearchHit

# Abaixo disto o chunk não vale o custo de contexto: é ruído de chunking.
SCORE_MINIMO = 1e-4


@dataclass
class ContextBlock:
    texto: str
    citacao: str
    selo: str = "DOCUMENTAL"


def formatar_citacao(hit: SearchHit) -> str:
    # guia > capítulo > seção. O capítulo é o que dá sentido: "AGENTE
    # ETIOLÓGICO" não informa nada, "LEPTOSPIROSE > AGENTE ETIOLÓGICO" informa
    # tudo. Antes entrava o contador de profundidade no lugar dele.
    partes = [p for p in (hit.guia, hit.capitulo, hit.titulo) if p]
    return " › ".join(partes) if partes else f"chunk {hit.chunk_id}"


def build_context(hits: list[SearchHit], limite_caracteres: int = 6000) -> tuple[str, list[ContextBlock]]:
    """Monta o bloco de contexto e devolve também os blocos individuais,
    para o backend poder exibir as fontes ao usuário."""
    blocos: list[ContextBlock] = []
    usados = 0
    for h in hits:
        if h.score < SCORE_MINIMO:
            continue
        cit = formatar_citacao(h)
        # o contexto (guia > capitulo > secao) é prefixado no chunk porque
        # Contextual Retrieval; aqui repetimos a citação como cabeçalho para
        # o modelo conseguir citar e o usuário conseguir auditar
        corpo = h.corpo.strip()
        # Numeração pela POSIÇÃO no contexto, não pelo índice em `hits`.
        # Se um hit do meio cai abaixo de SCORE_MINIMO, o índice deixaria um
        # buraco: o contexto teria [Fonte 1],[Fonte 3],... enquanto a lista
        # `fontes` da API reporta n=1,2,3. O modelo citaria "[Fonte 3]" e o
        # frontend mostraria o documento errado — falha de auditabilidade.
        numero = len(blocos) + 1
        bloco_texto = f"[Fonte {numero}] {cit}\n{corpo}"
        if usados + len(bloco_texto) > limite_caracteres:
            break
        blocos.append(ContextBlock(texto=bloco_texto, citacao=cit))
        usados += len(bloco_texto)

    if not blocos:
        return ("", [])
    contexto = "\n\n---\n\n".join(b.texto for b in blocos)
    return contexto, blocos


SEM_RESPOSTA = (
    "Não encontrei essa informação nos guias de vigilância disponíveis. "
    "Para dados numéricos do município de Mossoró, consulte o dashboard."
)

INSTRUCOES = """Você é o assistente de vigilância epidemiológica do Brasil.
Responda SEMPRE em português do Brasil, com base EXCLUSIVAMENTE no contexto fornecido.

REGRAS:
- Nunca invente número, data, código ou nome de agente etiológico.
- Se o contexto não responder à pergunta, diga que não encontrou.
- Cite a fonte no final: [Fonte N].
- Use a sigla SRAG = Síndrome Respiratória Aguda Grave. Nunca expanda de outra forma.
- SE = semana epidemiológica, convenção SIVEP.
- Letalidade = óbitos / casos confirmados. Não é mortalidade.
"""
