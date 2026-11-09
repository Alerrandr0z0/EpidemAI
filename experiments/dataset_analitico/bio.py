"""Supervisão BIO lexical parcial: não anotar significa desconhecido, nunca O."""
import re

from pydantic import JsonValue

from .contratos import Exemplo, Fechado
from .exportacao import Politica, construir_entrada


class Token(Fechado):
    texto: str
    inicio: int
    fim: int


def tokenizar(pergunta: str) -> list[Token]:
    return [Token(texto=m.group(), inicio=m.start(), fim=m.end())
            for m in re.finditer(r"\w+|[^\w\s]", pergunta, flags=re.UNICODE)]


def exportar_joint(exemplo: Exemplo, politica: Politica) -> dict[str, JsonValue]:
    tokens = tokenizar(exemplo.pergunta)
    spans = exemplo.spans
    problemas = [
        {"codigo": "projecao_sem_relacoes_normalizadas", "spans": []},
        {"codigo": "anotacao_nao_certificada_completa", "spans": []},
    ]
    if exemplo.contexto:
        problemas.append({"codigo": "sem_supervisao_contextual", "spans": []})
    invalidos = set()
    alinhamentos = {}
    for i, span in enumerate(spans):
        if not 0 <= span.inicio < span.fim <= len(exemplo.pergunta) or (
            exemplo.pergunta[span.inicio:span.fim] != span.texto
        ):
            raise ValueError(f"span inválido: {exemplo.id}/{i}")
        indices = [j for j, t in enumerate(tokens) if span.inicio <= t.inicio and t.fim <= span.fim]
        if not indices or tokens[indices[0]].inicio != span.inicio or tokens[indices[-1]].fim != span.fim:
            invalidos.add(i)
            problemas.append({"codigo": "limite_desalinhado", "spans": [i]})
        else:
            alinhamentos[i] = indices
        for k in range(i):
            if span.inicio < spans[k].fim and spans[k].inicio < span.fim:
                invalidos.update((i, k))
                problemas.append({"codigo": "sobreposicao", "spans": [k, i]})
    bloqueados = {
        j for i in invalidos for j, t in enumerate(tokens)
        if t.inicio < spans[i].fim and spans[i].inicio < t.fim
    }
    bio = [None] * len(tokens)
    alinhados = 0
    for i, indices in alinhamentos.items():
        if i in invalidos or bloqueados.intersection(indices):
            continue
        alinhados += 1
        for pos, j in enumerate(indices):
            bio[j] = f"{'B' if pos == 0 else 'I'}-{spans[i].campo}"
    mascara = [label is not None for label in bio]
    return {
        "id": exemplo.id,
        "entrada": construir_entrada(exemplo, politica).model_dump(mode="json"),
        "tokens": [t.model_dump() for t in tokens],
        "supervisao": {"decisao": exemplo.decisao,
                       "metrica": exemplo.interpretacao.metrica if exemplo.interpretacao else None,
                       "bio": bio, "mascara_bio": mascara},
        "cobertura": {"anotacao_completa": False, "reconstroi_alvo": False,
                      "spans_total": len(spans), "spans_alinhados": alinhados,
                      "tokens_supervisionados": sum(mascara), "tokens_total": len(tokens),
                      "problemas": problemas},
    }
