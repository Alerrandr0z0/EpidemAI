"""Perfil estatístico, detecção de quase-duplicatas e estratificação de corpus NLU."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

from .avaliacao_nlu_unificado import avaliar_pedidos
from .contrato_nlu_unificado import DECISOES, AnotacaoNLU, validar_anotacao

TOPOLOGIAS = ("esclarecimento", "unico", "independente", "linear", "convergente", "divergente", "misto")
_ESPACOS = re.compile(r"\s+")
_DIGITOS = re.compile(r"\d")


def classificar_topologia(anotacao: AnotacaoNLU) -> str:
    """Classifica o grafo ``depende_de`` de uma anotação validada."""
    anotacao = validar_anotacao(anotacao)
    if anotacao.esclarecimento is not None or not anotacao.componentes:
        return "esclarecimento"
    comps = anotacao.componentes
    if len(comps) == 1:
        return "unico"
    arestas = [(dep, comp.id) for comp in comps for dep in comp.depende_de]
    if not arestas:
        return "independente"
    entrada = Counter(dst for _, dst in arestas)
    saida = Counter(src for src, _ in arestas)
    max_ent = max(entrada.values())
    max_sai = max(saida.values())
    if max_ent == 1 and max_sai == 1:
        return "linear" if len(arestas) == len(comps) - 1 else "misto"
    if max_ent > 1 and max_sai == 1:
        return "convergente"
    if max_sai > 1 and max_ent == 1:
        return "divergente"
    return "misto"


def perfil_corpus(anotacoes: Sequence[AnotacaoNLU]) -> dict:
    """Calcula contagens estruturais e de decisões para um lote de anotações."""
    por_n_comp: Counter[int] = Counter()
    por_topologia: Counter[str] = Counter()
    decisoes: Counter[str] = Counter({d: 0 for d in DECISOES})
    arestas_total = 0
    com_aresta = 0
    com_historico = 0
    decisoes_mistas = 0

    for item in anotacoes:
        anot = validar_anotacao(item)
        por_n_comp[len(anot.componentes)] += 1
        por_topologia[classificar_topologia(anot)] += 1
        if anot.entrada.historico:
            com_historico += 1
        decs_item = set()
        arestas_item = 0
        for comp in anot.componentes:
            decisoes[comp.decisao] += 1
            decs_item.add(comp.decisao)
            arestas_item += len(comp.depende_de)
        arestas_total += arestas_item
        if arestas_item > 0:
            com_aresta += 1
        if len(decs_item) > 1:
            decisoes_mistas += 1

    total = len(anotacoes)
    return {
        "total": total,
        "por_n_componentes": dict(sorted(por_n_comp.items())),
        "por_topologia": {k: por_topologia[k] for k in TOPOLOGIAS if por_topologia[k] > 0},
        "decisoes_componentes": dict(decisoes),
        "arestas_total": arestas_total,
        "arestas_media": round(arestas_total / total, 4) if total else 0.0,
        "exemplos_com_aresta": com_aresta,
        "exemplos_com_historico": com_historico,
        "exemplos_decisoes_mistas": decisoes_mistas,
    }


def _normalizar_pergunta(texto: str) -> str:
    decomposicao = unicodedata.normalize("NFKD", texto)
    sem_acentos = "".join(ch for ch in decomposicao if not unicodedata.combining(ch))
    mascarado = _DIGITOS.sub("0", sem_acentos.lower())
    return _ESPACOS.sub(" ", mascarado).strip()


def _shingles(texto: str, ngram: int) -> set[str]:
    norm = _normalizar_pergunta(texto)
    if len(norm) <= ngram:
        return {norm}
    return {norm[i : i + ngram] for i in range(len(norm) - ngram + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    uniao = len(a | b)
    return len(a & b) / uniao if uniao else 1.0


def quase_duplicatas(
    anotacoes: Sequence[AnotacaoNLU],
    referencia: Sequence[AnotacaoNLU] | None = None,
    *,
    limiar: float = 0.8,
    ngram: int = 5,
) -> list[dict]:
    """Detecta pares com alta similaridade de 5-gramas após normalizar dígitos e acentos."""
    if not 0.0 <= limiar <= 1.0:
        raise ValueError("limiar deve estar entre 0 e 1")
    if ngram < 1:
        raise ValueError("ngram deve ser positivo")

    shingles_a = [(a, _shingles(a.entrada.pergunta, ngram)) for a in anotacoes]
    pares: list[dict] = []
    if referencia is None:
        for i, (item_a, set_a) in enumerate(shingles_a):
            for item_b, set_b in shingles_a[i + 1 :]:
                sim = _jaccard(set_a, set_b)
                if sim >= limiar:
                    pares.append({
                        "id_a": item_a.id,
                        "id_b": item_b.id,
                        "familia_a": item_a.familia_id,
                        "familia_b": item_b.familia_id,
                        "similaridade": round(sim, 4),
                    })
    else:
        shingles_ref = [(b, _shingles(b.entrada.pergunta, ngram)) for b in referencia]
        for item_a, set_a in shingles_a:
            for item_b, set_b in shingles_ref:
                if item_a.id == item_b.id:
                    continue
                sim = _jaccard(set_a, set_b)
                if sim >= limiar:
                    pares.append({
                        "id_a": item_a.id,
                        "id_b": item_b.id,
                        "familia_a": item_a.familia_id,
                        "familia_b": item_b.familia_id,
                        "similaridade": round(sim, 4),
                    })
    pares.sort(key=lambda item: (-item["similaridade"], item["id_a"], item["id_b"]))
    return pares


def _texto_pergunta(item: AnotacaoNLU | str) -> str:
    return item if isinstance(item, str) else item.entrada.pergunta


def distancia_lexical(
    alvo: Sequence[AnotacaoNLU] | Sequence[str],
    referencia: Sequence[AnotacaoNLU] | Sequence[str],
    *,
    n: tuple[int, ...] = (3, 5),
) -> list[float]:
    """Similaridade máxima de n-gramas de caracteres de cada item em ``alvo`` contra ``referencia``."""
    if not n or any(k < 1 for k in n):
        raise ValueError("n deve conter inteiros positivos")
    if not alvo:
        return []
    if not referencia:
        return [0.0 for _ in alvo]

    textos_alvo = [_texto_pergunta(item) for item in alvo]
    textos_ref = [_texto_pergunta(item) for item in referencia]
    ref_shingles = {k: [_shingles(txt, k) for txt in textos_ref] for k in n}

    resultados: list[float] = []
    for txt in textos_alvo:
        melhor_por_k = []
        for k in n:
            sh = _shingles(txt, k)
            melhor_por_k.append(max(_jaccard(sh, r) for r in ref_shingles[k]))
        resultados.append(round(sum(melhor_por_k) / len(melhor_por_k), 6))
    return resultados


def avaliar_por_estrato(
    ouro: Sequence[AnotacaoNLU],
    previsoes: Sequence[AnotacaoNLU],
    *,
    chave: Callable[[AnotacaoNLU], str] = classificar_topologia,
) -> dict[str, dict]:
    """Calcula ``avaliar_pedidos`` separadamente para cada estrato definido por ``chave``."""
    if len(ouro) != len(previsoes):
        raise ValueError("cada pedido exige exatamente uma previsão")
    grupos_ouro: dict[str, list[AnotacaoNLU]] = defaultdict(list)
    grupos_prev: dict[str, list[AnotacaoNLU]] = defaultdict(list)
    for orig, pred in zip(ouro, previsoes, strict=True):
        estrato = chave(orig)
        grupos_ouro[estrato].append(orig)
        grupos_prev[estrato].append(pred)
    return {
        estrato: avaliar_pedidos(grupos_ouro[estrato], grupos_prev[estrato])
        for estrato in sorted(grupos_ouro)
    }


def _carregar_jsonl(caminho: Path) -> list[AnotacaoNLU]:
    with caminho.open("r", encoding="utf-8") as arq:
        return [AnotacaoNLU.model_validate_json(linha) for linha in arq if linha.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="acao", required=True)

    p_perf = sub.add_parser("perfil", help="Gera estatísticas estruturais de um JSONL")
    p_perf.add_argument("arquivo", type=Path)

    p_dup = sub.add_parser("quase-duplicatas", help="Lista pares acima do limiar de similaridade")
    p_dup.add_argument("arquivo", type=Path)
    p_dup.add_argument("--referencia", type=Path, default=None)
    p_dup.add_argument("--limiar", type=float, default=0.8)

    args = parser.parse_args(argv)
    anotacoes = _carregar_jsonl(args.arquivo)
    if args.acao == "perfil":
        print(json.dumps(perfil_corpus(anotacoes), ensure_ascii=False, indent=2))
        return 0
    referencia = _carregar_jsonl(args.referencia) if args.referencia else None
    pares = quase_duplicatas(anotacoes, referencia, limiar=args.limiar)
    print(json.dumps({"total_pares": len(pares), "pares": pares}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
