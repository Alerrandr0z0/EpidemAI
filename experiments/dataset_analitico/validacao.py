"""Validação referencial; não certifica correção epidemiológica."""
import json

from .contratos import Evidencia, Exemplo, Familia, Fonte


def _indexar(itens):
    resultado = {}
    for item in itens:
        if item.id in resultado:
            raise ValueError(f"ID duplicado: {item.id}")
        resultado[item.id] = item
    return resultado


def _abstrair_valores(obj):
    if isinstance(obj, dict):
        return {
            k: "<VALOR>" if k in {"valor", "limite", "inicio", "fim"} and v is not None
            else _abstrair_valores(v)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_abstrair_valores(v) for v in obj]
    return obj


def _atomos(obj):
    if isinstance(obj, dict):
        if "campo" in obj and "valor" in obj:
            yield obj
        for v in obj.values():
            yield from _atomos(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _atomos(v)


def validar_estrutura(exemplos: list[Exemplo], familias: list[Familia], evidencias: list[Evidencia]) -> None:
    """Invariantes comuns à CLI e a consumidores diretos de particionar."""
    _indexar(exemplos)
    familias_por_id = _indexar(familias)
    evidencias_por_id = _indexar(evidencias)
    conversas, perguntas, moldes = {}, {}, {}
    turnos = {}
    for ex in exemplos:
        # Revalidar também instâncias alteradas via assignment/model_copy.
        Exemplo.model_validate(ex.model_dump())
        if ex.familia_id not in familias_por_id:
            raise ValueError(f"família inexistente: {ex.id}")
        if ex.conversa_id:
            anterior = conversas.setdefault(ex.conversa_id, ex.familia_id)
            if anterior != ex.familia_id:
                raise ValueError(f"conversa em famílias diferentes: {ex.conversa_id}")
            chave = (ex.conversa_id, ex.turno)
            if chave in turnos:
                raise ValueError(f"turno duplicado: {ex.id}")
            turnos[chave] = ex
        texto = " ".join(ex.pergunta.casefold().split())
        anterior = perguntas.setdefault((texto, tuple(ex.contexto)), ex.familia_id)
        if anterior != ex.familia_id:
            raise ValueError(f"pergunta duplicada entre famílias: {ex.id}")
        if ex.interpretacao:
            molde = json.dumps(_abstrair_valores(ex.interpretacao.model_dump()), sort_keys=True)
            particao = familias_por_id[ex.familia_id].particao
            anterior = moldes.setdefault(molde, particao)
            if anterior != particao:
                raise ValueError(f"molde semântico cruza partições: {ex.id}")
        for ref in ex.evidencia_ids:
            if ref not in evidencias_por_id:
                raise ValueError(f"evidência inexistente: {ref}")
        for span in ex.spans:
            if not 0 <= span.inicio < span.fim <= len(ex.pergunta):
                raise ValueError(f"span fora da pergunta: {ex.id}")
            if ex.pergunta[span.inicio:span.fim] != span.texto:
                raise ValueError(f"span incorreto: {ex.id}")
        for origem in ex.origens_contextuais:
            if origem.turno_contexto > len(ex.contexto) or origem.texto not in ex.contexto[origem.turno_contexto - 1]:
                raise ValueError(f"origem ausente no contexto: {ex.id}")
            atomos = list(_atomos(ex.interpretacao.model_dump())) if ex.interpretacao else []
            if ex.interpretacao and ex.interpretacao.tempo:
                tempo = ex.interpretacao.tempo
                atomos.extend({"campo": tempo.eixo, "valor": v}
                              for v in (tempo.inicio, tempo.fim) if v is not None)
            if not any(a["campo"] == origem.campo and (
                a["valor"] == origem.valor or (
                    a.get("operador") in {"in", "not_in"}
                    and isinstance(a["valor"], list) and origem.valor in a["valor"]
                )
            ) for a in atomos):
                raise ValueError(f"valor herdado não corresponde à interpretação: {ex.id}")
    for (conversa, turno), ex in turnos.items():
        anteriores = [turnos.get((conversa, i)) for i in range(1, turno)]
        if any(a is None for a in anteriores) or ex.contexto != [a.pergunta for a in anteriores]:
            raise ValueError(f"contexto não corresponde aos turnos da conversa: {ex.id}")


def validar_corpus(
    exemplos: list[Exemplo], familias: list[Familia],
    evidencias: list[Evidencia], fontes: list[Fonte],
) -> None:
    validar_estrutura(exemplos, familias, evidencias)
    fontes_por_id = _indexar(fontes)
    for ev in evidencias:
        if ev.fonte_id not in fontes_por_id:
            raise ValueError(f"fonte inexistente: {ev.fonte_id}")
        total = fontes_por_id[ev.fonte_id].paginas_pdf
        if not 1 <= ev.pagina_inicio <= ev.pagina_fim <= total:
            raise ValueError(f"página inválida: {ev.id}")
