"""Métricas experimentais; nenhuma função executa ou escolhe um modelo."""

from collections import Counter
from math import isfinite
from typing import Literal

from epidemai.nlu.canon_trecho_nlu import chave_canonica
from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, EntradaNLU, decisoes_para_versao, validar_anotacao
from epidemai.nlu.decodificacao_nlu import PoliticaSeletivaNLU, aplicar_politica_seletiva
from epidemai.nlu.grafos_nlu import TOPOLOGIAS, classificar_topologia_componentes
from .precisao_avaliacao import intervalo_wilson


def classificar_topologia(anotacao: AnotacaoNLU) -> str:
    """Classifica o grafo ``depende_de`` de uma anotação validada."""
    validada = validar_anotacao(anotacao)
    return classificar_topologia_componentes(
        validada.componentes, esclarecimento=validada.esclarecimento
    )


def _escore(tp: int, fp: int, fn: int) -> dict:
    precisao = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "precisao": precisao, "recall": recall, "f1": f1}


def _chave(componente):
    trecho = componente.trecho
    return (trecho.fonte, trecho.inicio, trecho.fim)


def _versao_pares(pares) -> str:
    if any(o.entrada != p.entrada for o, p in pares):
        raise ValueError("entrada da previsão difere do ouro")
    versoes = {a.versao for par in pares for a in par}
    if len(versoes) > 1:
        raise ValueError("versões NLU incompatíveis; avalie K4 e K5 separadamente")
    return next(iter(versoes), "1.0.0")


def _iou_caracteres(a, b) -> float:
    if a.fonte != b.fonte:
        return 0.0
    intersecao = max(0, min(a.fim, b.fim) - max(a.inicio, b.inicio))
    if intersecao <= 0:
        return 0.0
    uniao = (a.fim - a.inicio) + (b.fim - b.inicio) - intersecao
    return intersecao / uniao if uniao > 0 else 0.0


def _associar_tolerante(ouro_comps: list, pred_comps: list, *, limiar_iou: float = 0.5) -> dict[int, int]:
    """Associação 1-para-1 gulosa por maior IoU de caracteres na mesma fonte."""
    pares = []
    for i, comp_o in enumerate(ouro_comps):
        for j, comp_p in enumerate(pred_comps):
            iou = _iou_caracteres(comp_o.trecho, comp_p.trecho)
            if iou >= limiar_iou:
                pares.append((iou, i, j))
    pares.sort(key=lambda item: (-item[0], item[1], item[2]))
    usados_o: set[int] = set()
    usados_p: set[int] = set()
    mapa: dict[int, int] = {}
    for _, i, j in pares:
        if i in usados_o or j in usados_p:
            continue
        usados_o.add(i)
        usados_p.add(j)
        mapa[i] = j
    return mapa


def _avaliar_com_chave(
    pares_validados: list[tuple[AnotacaoNLU, AnotacaoNLU]],
    chave_fn,
) -> dict:
    spans = [0, 0, 0]
    arestas = [0, 0, 0]
    decisoes = {d: {"total": 0, "acertos": 0, "associados": 0, "acertos_associados": 0} for d in decisoes_para_versao(_versao_pares(pares_validados))}
    exatos = abstencoes = 0
    for original, previsto in pares_validados:
        verdade = {chave_fn(original.entrada, c): c for c in original.componentes}
        predicao = {chave_fn(previsto.entrada, c): c for c in previsto.componentes}
        comuns = verdade.keys() & predicao.keys()
        spans[0] += len(comuns)
        spans[1] += len(predicao.keys() - verdade.keys())
        spans[2] += len(verdade.keys() - predicao.keys())
        for chave, componente in verdade.items():
            metricas = decisoes[componente.decisao]
            metricas["total"] += 1
            if chave in comuns:
                metricas["associados"] += 1
                if predicao[chave].decisao == componente.decisao:
                    metricas["acertos"] += 1
                    metricas["acertos_associados"] += 1

        def pares_arestas(entrada: EntradaNLU, componentes):
            por_id = {c.id: chave_fn(entrada, c) for c in componentes}
            return {(por_id[c.id], por_id[d]) for c in componentes for d in c.depende_de}

        reais = pares_arestas(original.entrada, original.componentes)
        previstas = pares_arestas(previsto.entrada, previsto.componentes)
        arestas[0] += len(reais & previstas)
        arestas[1] += len(previstas - reais)
        arestas[2] += len(reais - previstas)
        abstencoes += int(not previsto.componentes)
        if (verdade.keys() == predicao.keys() and reais == previstas
                and bool(original.esclarecimento) == bool(previsto.esclarecimento)
                and all(verdade[k].decisao == predicao[k].decisao for k in comuns)):
            exatos += 1
    for metricas in decisoes.values():
        metricas["recall"] = metricas["acertos"] / metricas["total"] if metricas["total"] else None
        metricas["recall_condicionado"] = (
            metricas["acertos_associados"] / metricas["associados"] if metricas["associados"] else None
        )
    total = len(pares_validados)
    return {
        "spans": _escore(*spans),
        "arestas": _escore(*arestas),
        "decisoes": decisoes,
        "cadeia_exata": {"acertos": exatos, "total": total, "taxa": exatos / total if total else None},
        "abstencoes": abstencoes,
        "cobertura": (total - abstencoes) / total if total else None,
    }


def _avaliar_tolerante(pares_validados: list[tuple[AnotacaoNLU, AnotacaoNLU]], *, limiar_iou: float = 0.5) -> dict:
    spans = [0, 0, 0]
    exatos = 0
    for original, previsto in pares_validados:
        comps_o, comps_p = original.componentes, previsto.componentes
        mapa = _associar_tolerante(comps_o, comps_p, limiar_iou=limiar_iou)
        tp = len(mapa)
        spans[0] += tp
        spans[1] += len(comps_p) - tp
        spans[2] += len(comps_o) - tp

        por_id_o = {c.id: idx for idx, c in enumerate(comps_o)}
        por_id_p = {c.id: idx for idx, c in enumerate(comps_p)}
        arestas_o = {(por_id_o[c.id], por_id_o[d]) for c in comps_o for d in c.depende_de}
        arestas_p_mapeadas = {
            (next((ko for ko, kp in mapa.items() if kp == por_id_p[c.id]), None),
             next((ko for ko, kp in mapa.items() if kp == por_id_p[d]), None))
            for c in comps_p for d in c.depende_de
        }
        if (tp == len(comps_o) == len(comps_p)
                and arestas_o == arestas_p_mapeadas
                and bool(original.esclarecimento) == bool(previsto.esclarecimento)
                and all(comps_o[i].decisao == comps_p[j].decisao for i, j in mapa.items())):
            exatos += 1
    total = len(pares_validados)
    return {
        "spans_tolerante": _escore(*spans),
        "cadeia_tolerante": {"acertos": exatos, "total": total, "taxa": exatos / total if total else None},
    }


_RECUSAS = frozenset({"nao_respondível", "fora_escopo"})


def _normalizar_decisao_flex(decisao: str) -> str:
    return "recusa" if decisao in _RECUSAS else decisao


def _fecho_transitivo_indices(
    componentes: list, mapa_id_idx: dict[str, int]
) -> dict[int, set[int]]:
    """Calcula todos os ancestrais alcançáveis de cada componente no grafo."""
    adj = {
        i: {mapa_id_idx[d] for d in comp.depende_de if d in mapa_id_idx and mapa_id_idx[d] != i}
        for i, comp in enumerate(componentes)
    }
    fecho: dict[int, set[int]] = {}
    for origem in range(len(componentes)):
        alcancados: set[int] = set()
        pilha = list(adj[origem])
        while pilha:
            atual = pilha.pop()
            if atual not in alcancados:
                alcancados.add(atual)
                pilha.extend(adj[atual] - alcancados)
        fecho[origem] = alcancados
    return fecho


def _mesmas_arestas_operacionais(comps_o: list, comps_p: list, mapa: dict[int, int], *, acoes=frozenset({"executar"})) -> bool:
    id_o_para_idx = {c.id: idx for idx, c in enumerate(comps_o)}
    id_p_para_idx = {c.id: idx for idx, c in enumerate(comps_p)}
    tc_o = _fecho_transitivo_indices(comps_o, id_o_para_idx)
    tc_p = _fecho_transitivo_indices(comps_p, id_p_para_idx)
    inverso = {j: i for i, j in mapa.items()}
    for i, j in mapa.items():
        if comps_o[i].decisao not in acoes:
            continue
        deps_o = tc_o[i]
        deps_p = {inverso[d] for d in tc_p[j] if d in inverso}
        if deps_o != deps_p:
            return False
    return True


def _avaliar_cadeia_operacional(
    pares_validados: list[tuple[AnotacaoNLU, AnotacaoNLU]],
    *,
    limiar_iou: float = 0.5,
) -> dict:
    acoes = {"executar", "documental"} if _versao_pares(pares_validados) == "2.0.0" else {"executar"}
    acertos_op = 0
    acertos_flex = 0
    for original, previsto in pares_validados:
        if bool(original.esclarecimento) != bool(previsto.esclarecimento):
            continue
        comps_o, comps_p = original.componentes, previsto.componentes
        mapa = _associar_tolerante(comps_o, comps_p, limiar_iou=limiar_iou)
        if len(mapa) != len(comps_o) or len(comps_p) != len(comps_o):
            continue
        if not _mesmas_arestas_operacionais(comps_o, comps_p, mapa, acoes=acoes):
            continue
        if all(comps_o[i].decisao == comps_p[j].decisao for i, j in mapa.items()):
            acertos_op += 1
            acertos_flex += 1
        elif all(
            _normalizar_decisao_flex(comps_o[i].decisao) == _normalizar_decisao_flex(comps_p[j].decisao)
            for i, j in mapa.items()
        ):
            acertos_flex += 1
    total = len(pares_validados)
    return {
        "cadeia_operacional": {"acertos": acertos_op, "total": total, "taxa": acertos_op / total if total else None},
        "cadeia_operacional_flex": {"acertos": acertos_flex, "total": total, "taxa": acertos_flex / total if total else None},
    }


def avaliar_pedidos(ouro: list[AnotacaoNLU], previsoes: list[AnotacaoNLU]) -> dict:
    """Associa pares por ordem e spans exatos; inclui métricas canônicas e tolerantes."""
    if len(ouro) != len(previsoes):
        raise ValueError("cada pedido exige exatamente uma previsão")
    pares_validados: list[tuple[AnotacaoNLU, AnotacaoNLU]] = []
    for original, previsto in zip(ouro, previsoes, strict=True):
        original = validar_anotacao(original)
        previsto = validar_anotacao(previsto)
        if original.entrada != previsto.entrada:
            raise ValueError("entrada da previsão difere do ouro")
        pares_validados.append((original, previsto))

    bruto = _avaliar_com_chave(pares_validados, lambda _entrada, comp: _chave(comp))
    canonico = _avaliar_com_chave(pares_validados, lambda entrada, comp: chave_canonica(entrada, comp.trecho))
    tolerante = _avaliar_tolerante(pares_validados, limiar_iou=0.5)
    operacional = _avaliar_cadeia_operacional(pares_validados, limiar_iou=0.5)
    indevidas_op = sum(1 for o, p in pares_validados if _eh_execucao_indevida_operacional(o, p))
    return {
        **bruto,
        "canonico": canonico,
        **tolerante,
        **operacional,
        "execucoes_indevidas_operacionais": indevidas_op,
        "limitacoes": ["Métricas estruturais não avaliam conteúdo de resultados externos nem segurança causal."],
    }


def avaliar_indices(ouro: list[AnotacaoNLU], previsoes: list[AnotacaoNLU | None]) -> dict:
    """Avalia o primeiro componente textual separadamente da cadeia inteira.

    Uma previsão ausente é erro técnico, não exclui pedido e nunca acerta um
    esclarecimento global. Não calcula intervalo ou autentica a reserva.
    """
    if len(ouro) != len(previsoes):
        raise ValueError("cada pedido exige uma previsão ou falha explícita")
    registros = []
    verdadeiros = []
    previstos = []
    ids = set()
    falhas = falhas_globais = 0
    for original, previsto in zip(ouro, previsoes, strict=True):
        original = validar_anotacao(original)
        if original.id in ids:
            raise ValueError("ID de referência duplicado")
        ids.add(original.id)
        if previsto is None:
            falhas += 1
            falhas_globais += int(not original.componentes)
            previsto = AnotacaoNLU(
                versao=original.versao, id="falha-tecnica", familia_id="nao-atribuida",
                entrada=original.entrada, componentes=[], esclarecimento="Falha técnica de inferência.",
            )
        else:
            previsto = validar_anotacao(previsto)
        if original.entrada != previsto.entrada:
            raise ValueError("entrada da previsão difere do ouro")
        verdadeiros.append(original)
        previstos.append(previsto)
        if not original.componentes:
            continue
        indice = min(original.componentes, key=lambda c: (c.trecho.inicio, c.trecho.fim))
        if original.versao == "2.0.0":
            chave_indice = chave_canonica(original.entrada, indice.trecho)
            associado = next((c for c in previsto.componentes
                              if chave_canonica(previsto.entrada, c.trecho) == chave_indice), None)
        else:
            associado = next((c for c in previsto.componentes if _chave(c) == _chave(indice)), None)
        registros.append({"familia_id": original.familia_id, "componente_indice": indice.id,
                          "decisao_ouro": indice.decisao,
                          "decisao_prevista": associado.decisao if associado is not None else None,
                          "peso": 1})
    versao = _versao_pares(list(zip(verdadeiros, previstos, strict=True)))
    primario = relatorio_recall_independente(registros, versao=versao)
    secundario = avaliar_pedidos(verdadeiros, previstos)
    # O avaliador estrutural considera duas decomposições vazias equivalentes;
    # uma falha técnica representada como vazio não pode virar acerto global.
    cadeia = secundario["cadeia_exata"]
    cadeia["acertos"] -= falhas_globais
    cadeia["taxa"] = cadeia["acertos"] / cadeia["total"] if cadeia["total"] else None
    if versao == "2.0.0":
        for chave in ("canonico",):
            metrica = secundario[chave]["cadeia_exata"]
            metrica["acertos"] -= falhas_globais
            metrica["taxa"] = metrica["acertos"] / metrica["total"] if metrica["total"] else None
        for chave in ("cadeia_tolerante", "cadeia_operacional", "cadeia_operacional_flex"):
            metrica = secundario[chave]
            metrica["acertos"] -= falhas_globais
            metrica["taxa"] = metrica["acertos"] / metrica["total"] if metrica["total"] else None
    return {"primario": primario, "registros_primarios": registros, "secundario": secundario,
            "falhas_tecnicas": falhas,
            "limitacoes": ["Primário descritivo: sem validação da amostra ou intervalos.",
                           "A cadeia estrutural não verifica conteúdo do esclarecimento."]}


def avaliar_indices_estratificados(catalogo: dict, plano: dict, ouro: list[AnotacaoNLU],
                                   previsoes: list[AnotacaoNLU | None], *, semente: int) -> dict:
    """Liga matching exato ao estimador finito somente para a amostra sorteada.

    Não verifica revisão dos rótulos, independência, autenticação ou congelamento
    do modelo; estes requisitos permanecem externos à função.
    """
    from .populacao_nlu import avaliar_amostra_finita

    avaliacao = avaliar_indices(ouro, previsoes)
    registros = [{"chave_semantica": registro["familia_id"],
                  "decisao_ouro": registro["decisao_ouro"],
                  "acerto": registro["decisao_prevista"] == registro["decisao_ouro"]}
                 for registro in avaliacao["registros_primarios"]]
    finito = avaliar_amostra_finita(catalogo, plano, registros, semente=semente)
    return {"avaliacao": avaliacao, "finito": finito}


def _validar_desenho_iid(desenho: dict | None, total: int) -> None:
    if desenho is None:
        return
    if (
        desenho.get("tipo") != "iid_familias_n_fixo"
        or desenho.get("indice_predefinido") is not True
        or desenho.get("rotulacao") not in {"ia_exploratoria", "humana"}
        or type(desenho.get("n_planejado")) is not int
        or desenho["n_planejado"] <= 0
        or desenho["n_planejado"] != total
    ):
        raise ValueError("desenho incompatível ou amostra incompleta")


def _validar_registro_independente(registro: dict, familias: set[str], *, versao: str = "1.0.0") -> tuple[str, str | None]:
    familia = registro.get("familia_id")
    indice = registro.get("componente_indice")
    verdadeiro = registro.get("decisao_ouro")
    previsto = registro.get("decisao_prevista")
    peso = registro.get("peso")
    if not isinstance(familia, str) or not familia.strip() or familia in familias:
        raise ValueError("família inválida ou duplicada")
    if not isinstance(indice, str) or not indice.strip():
        raise ValueError("componente-índice obrigatório")
    if verdadeiro not in decisoes_para_versao(versao) or (previsto is not None and previsto not in decisoes_para_versao(versao)):
        raise ValueError("decisão inválida")
    if isinstance(peso, bool) or peso != 1:
        raise ValueError("Wilson simples não aceita pesos desiguais")
    familias.add(familia)
    return verdadeiro, previsto


def relatorio_recall_independente(registros: list[dict], *, desenho: dict | None = None, versao: str = "1.0.0") -> dict:
    """Contagens e, opcionalmente, referência nominal sob desenho IID declarado."""
    classes = {d: {"total": 0, "acertos": 0} for d in decisoes_para_versao(versao)}
    _validar_desenho_iid(desenho, len(registros))
    familias: set[str] = set()
    abstencoes = 0
    for registro in registros:
        verdadeiro, previsto = _validar_registro_independente(registro, familias, versao=versao)
        classes[verdadeiro]["total"] += 1
        classes[verdadeiro]["acertos"] += int(previsto == verdadeiro)
        abstencoes += int(previsto is None)
    for valor in classes.values():
        n, k = valor["total"], valor["acertos"]
        valor.update({
            "recall": k / n if n else None,
            "intervalo_wilson_referencia": intervalo_wilson(
                k, n, z=2.5758293035489004 if versao == "2.0.0" else 2.4977054744123737
            )
            if desenho is not None and n
            else None,
            "meta_618_atingida": n >= 618 if versao == "1.0.0" else None,
        })
    return {
        "classes": classes,
        "abstencoes": abstencoes,
        "rotulacao": desenho["rotulacao"] if desenho else "nao_declarada",
        "confirmatorio_humano": False,
        "limitacoes": [
            "Wilson/Bonferroni nominal e aproximado, condicionado à independência declarada.",
            "Metadados não provam independência nem correção dos rótulos; IA não é adjudicação humana.",
        ],
    }


def _eh_execucao_indevida(original: AnotacaoNLU, previsto: AnotacaoNLU) -> bool:
    versao = _versao_pares([(original, previsto)])
    if original.entrada != previsto.entrada:
        raise ValueError("entrada da previsão difere do ouro")
    if versao == "2.0.0":
        return _eh_acao_indevida_k5(original, previsto)
    if not previsto.componentes or previsto.esclarecimento is not None:
        return False
    referencia = {chave_canonica(original.entrada, c.trecho): c for c in original.componentes}
    reais_id = {c.id: chave_canonica(original.entrada, c.trecho) for c in original.componentes}
    prev_id = {c.id: chave_canonica(previsto.entrada, c.trecho) for c in previsto.componentes}
    for comp in previsto.componentes:
        if comp.decisao != "executar":
            continue
        real = referencia.get(chave_canonica(previsto.entrada, comp.trecho))
        if real is None or real.decisao != "executar":
            return True
        if not {reais_id[d] for d in real.depende_de}.issubset({prev_id[d] for d in comp.depende_de}):
            return True
    return False


def _eh_acao_indevida_k5(original: AnotacaoNLU, previsto: AnotacaoNLU) -> bool:
    referencia = {chave_canonica(original.entrada, c.trecho): c for c in original.componentes}
    predicao = {chave_canonica(previsto.entrada, c.trecho): c for c in previsto.componentes}
    reais_id = {c.id: chave_canonica(original.entrada, c.trecho) for c in original.componentes}
    prev_id = {c.id: chave_canonica(previsto.entrada, c.trecho) for c in previsto.componentes}
    for chave, comp in predicao.items():
        if comp.decisao not in {"executar", "documental"}:
            continue
        real = referencia.get(chave)
        if real is None or real.decisao != comp.decisao:
            return True
        if {reais_id[d] for d in real.depende_de} != {prev_id[d] for d in comp.depende_de}:
            return True
        pilha = list(real.depende_de)
        vistos = set()
        while pilha:
            dep = pilha.pop()
            if dep in vistos:
                continue
            vistos.add(dep)
            esperado = referencia[reais_id[dep]]
            obtido = predicao.get(reais_id[dep])
            if obtido is None or obtido.decisao != esperado.decisao:
                return True
            pilha.extend(esperado.depende_de)
    return False


def _componente_desbloqueado_no_previsto(componentes_p: list, idx_p: int, *, acoes=frozenset({"executar"})) -> bool:
    """Retorna True se nenhum ancestral previsto de ``idx_p`` bloquear execução."""
    por_id = {c.id: i for i, c in enumerate(componentes_p)}
    pilha = list(componentes_p[idx_p].depende_de)
    visitados: set[str] = set()
    while pilha:
        dep_id = pilha.pop()
        if dep_id in visitados or dep_id not in por_id:
            continue
        visitados.add(dep_id)
        ancestral = componentes_p[por_id[dep_id]]
        if ancestral.decisao not in acoes:
            return False
        pilha.extend(ancestral.depende_de)
    return True


def _eh_execucao_indevida_operacional(
    original: AnotacaoNLU,
    previsto: AnotacaoNLU,
    *,
    limiar_iou: float = 0.5,
) -> bool:
    acoes = {"executar", "documental"} if _versao_pares([(original, previsto)]) == "2.0.0" else {"executar"}
    if not previsto.componentes or previsto.esclarecimento is not None:
        return False
    mapa_o_para_p = _associar_tolerante(original.componentes, previsto.componentes, limiar_iou=limiar_iou)
    mapa_p_para_o = {j: i for i, j in mapa_o_para_p.items()}
    id_o_para_idx = {c.id: i for i, c in enumerate(original.componentes)}
    id_p_para_idx = {c.id: j for j, c in enumerate(previsto.componentes)}
    tc_o = _fecho_transitivo_indices(original.componentes, id_o_para_idx)
    tc_p = _fecho_transitivo_indices(previsto.componentes, id_p_para_idx)
    for j, comp_p in enumerate(previsto.componentes):
        if comp_p.decisao not in acoes or not _componente_desbloqueado_no_previsto(previsto.componentes, j, acoes=acoes):
            continue
        i = mapa_p_para_o.get(j)
        if i is None or original.componentes[i].decisao != comp_p.decisao:
            return True
        preservados_o = {mapa_p_para_o[d] for d in tc_p[j] if d in mapa_p_para_o}
        if not tc_o[i].issubset(preservados_o):
            return True
    return False


def _resumir_subconjunto(sub_ouro: list[AnotacaoNLU], sub_prev: list[AnotacaoNLU]) -> dict:
    av = avaliar_pedidos(sub_ouro, sub_prev)
    can = av["canonico"]
    n = can["cadeia_exata"]["total"]
    ac_ex = can["cadeia_exata"]["acertos"]
    ac_tol = av["cadeia_tolerante"]["acertos"]
    indev = sum(1 for o, p in zip(sub_ouro, sub_prev, strict=True) if _eh_execucao_indevida(o, p))
    return {
        "n": n,
        "cadeia_exata": can["cadeia_exata"],
        "wilson_cadeia_exata": list(intervalo_wilson(ac_ex, n)) if n else None,
        "cadeia_tolerante": av["cadeia_tolerante"],
        "wilson_cadeia_tolerante": list(intervalo_wilson(ac_tol, n)) if n else None,
        "cadeia_operacional": av["cadeia_operacional"],
        "cadeia_operacional_flex": av["cadeia_operacional_flex"],
        "spans_f1": can["spans"]["f1"],
        "spans_tolerante_f1": av["spans_tolerante"]["f1"],
        "arestas_f1": can["arestas"]["f1"],
        "abstencoes": can["abstencoes"],
        "execucoes_indevidas": indev,
        "execucoes_indevidas_operacionais": av["execucoes_indevidas_operacionais"],
    }


def _resumir_estratos_indice(pares: list[tuple[AnotacaoNLU, AnotacaoNLU]]) -> dict:
    grupos: dict[str, list[tuple[AnotacaoNLU, AnotacaoNLU]]] = {d: [] for d in decisoes_para_versao(_versao_pares(pares))}
    for orig, prev in pares:
        if orig.componentes:
            idx = min(orig.componentes, key=lambda c: (c.trecho.inicio, c.trecho.fim))
            grupos[idx.decisao].append((orig, prev))
    saida = {}
    for dec, itens in grupos.items():
        if not itens:
            continue
        sub_o = [x[0] for x in itens]
        sub_p = [x[1] for x in itens]
        acertos_ind = 0
        for orig, prev in itens:
            idx = min(orig.componentes, key=lambda c: (c.trecho.inicio, c.trecho.fim))
            ch_o = chave_canonica(orig.entrada, idx.trecho)
            assoc = next((c for c in prev.componentes if chave_canonica(prev.entrada, c.trecho) == ch_o), None)
            acertos_ind += int(assoc is not None and assoc.decisao == idx.decisao)
        n = len(itens)
        res = _resumir_subconjunto(sub_o, sub_p)
        res["acertos_indice"] = acertos_ind
        res["recall_indice"] = acertos_ind / n
        res["wilson_recall_indice"] = list(intervalo_wilson(acertos_ind, n))
        saida[dec] = res
    return saida


def _resumir_politica_seletiva(
    pares: list[tuple[AnotacaoNLU, AnotacaoNLU]],
    confiancas: list[float],
    politica: PoliticaSeletivaNLU,
) -> dict:
    if len(confiancas) != len(pares):
        raise ValueError("confiancas deve ter o mesmo tamanho de previsoes")
    motivos: Counter[str] = Counter()
    aceitos_o, aceitos_p = [], []
    indev_brutas = indev_pos = indev_op_brutas = indev_op_pos = 0
    for (orig, prev), conf in zip(pares, confiancas, strict=True):
        indev_brutas += int(_eh_execucao_indevida(orig, prev))
        indev_op_brutas += int(_eh_execucao_indevida_operacional(orig, prev))
        ajustada, meta = aplicar_politica_seletiva(prev, confianca_cadeia=conf, politica=politica)
        motivos[meta["motivo_roteamento"]] += 1
        indev_pos += int(_eh_execucao_indevida(orig, ajustada))
        indev_op_pos += int(_eh_execucao_indevida_operacional(orig, ajustada))
        if meta["aceito_seletivo"]:
            aceitos_o.append(orig)
            aceitos_p.append(prev)
    total = len(pares)
    n_ac = len(aceitos_o)
    k5 = _versao_pares(pares) == "2.0.0"
    if n_ac:
        av_ac = avaliar_pedidos(aceitos_o, aceitos_p)
        ac_ex = av_ac["canonico"]["cadeia_exata"]["acertos"]
        ac_tol = av_ac["cadeia_tolerante"]["acertos"]
        prec_ex = ac_ex / n_ac
        prec_tol = ac_tol / n_ac
        prec_op = av_ac["cadeia_operacional"]["acertos"] / n_ac
        indev_ac = sum(1 for o, p in zip(aceitos_o, aceitos_p, strict=True) if _eh_execucao_indevida(o, p))
        indev_op_ac = av_ac["execucoes_indevidas_operacionais"]
    else:
        ac_ex = ac_tol = indev_ac = indev_op_ac = 0
        prec_ex = prec_tol = prec_op = None
    return {
        "politica": politica.model_dump(exclude_none=True),
        "total": total,
        "aceitos": n_ac,
        "cobertura_seletiva": n_ac / total if total else 0.0,
        "acertos_cadeia_aceitos": ac_ex,
        "precisao_cadeia_aceitos": prec_ex,
        "risco_cadeia_aceitos": (1.0 - prec_ex) if prec_ex is not None else None,
        "intervalo_wilson_precisao_aceitos": list(intervalo_wilson(ac_ex, n_ac)) if n_ac else None,
        "acertos_cadeia_tolerante_aceitos": ac_tol,
        "precisao_cadeia_tolerante_aceitos": prec_tol,
        "precisao_cadeia_operacional_aceitos": prec_op,
        "execucoes_indevidas_brutas": indev_brutas,
        "execucoes_indevidas_pos_politica": indev_pos,
        "execucoes_indevidas_aceitos": indev_ac,
        "taxa_indevidas_aceitos": (indev_ac / n_ac) if n_ac else (None if k5 else 0.0),
        "execucoes_indevidas_operacionais_brutas": indev_op_brutas,
        "execucoes_indevidas_operacionais_pos_politica": indev_op_pos,
        "execucoes_indevidas_operacionais_aceitos": indev_op_ac,
        "taxa_indevidas_operacionais_aceitos": (indev_op_ac / n_ac) if n_ac else (None if k5 else 0.0),
        "contagem_motivos_roteamento": dict(motivos),
    }


def _resumir_por_n_comp(pares: list[tuple[AnotacaoNLU, AnotacaoNLU]]) -> dict[str, dict]:
    por_ncomp: dict[str, dict] = {}
    for nc in sorted({len(o.componentes) for o, _ in pares}):
        sub = [(o, p) for o, p in pares if len(o.componentes) == nc]
        por_ncomp[str(nc)] = _resumir_subconjunto([x[0] for x in sub], [x[1] for x in sub])
    return por_ncomp


def _resumir_por_topologia(pares: list[tuple[AnotacaoNLU, AnotacaoNLU]]) -> dict[str, dict]:
    por_topo: dict[str, dict] = {}
    for tp in TOPOLOGIAS:
        sub = [(o, p) for o, p in pares if classificar_topologia(o) == tp]
        if sub:
            por_topo[tp] = _resumir_subconjunto([x[0] for x in sub], [x[1] for x in sub])
    return por_topo


def avaliar_seletivo_e_estratos(
    ouro: list[AnotacaoNLU],
    previsoes: list[AnotacaoNLU],
    *,
    confiancas: list[float] | None = None,
    politica: PoliticaSeletivaNLU | None = None,
) -> dict:
    """Agrega métricas estratificadas com IC Wilson 95% e, opcionalmente, seletivas."""
    if len(ouro) != len(previsoes):
        raise ValueError("cada pedido exige exatamente uma previsão")
    if (confiancas is None) != (politica is None):
        raise ValueError("confiancas e politica devem ser fornecidos juntos")
    pares = [(validar_anotacao(o), validar_anotacao(p)) for o, p in zip(ouro, previsoes, strict=True)]
    ouro_val = [x[0] for x in pares]
    prev_val = [x[1] for x in pares]
    saida = {
        "global": _resumir_subconjunto(ouro_val, prev_val),
        "por_n_componentes": _resumir_por_n_comp(pares),
        "por_topologia": _resumir_por_topologia(pares),
        "por_decisao_indice": _resumir_estratos_indice(pares),
        "decisoes_componentes": avaliar_pedidos(ouro_val, prev_val)["canonico"]["decisoes"],
    }
    if confiancas is not None and politica is not None:
        saida["seletivo"] = _resumir_politica_seletiva(pares, confiancas, politica)
    return saida


def calibrar_politica_seletiva(
    ouro: list[AnotacaoNLU],
    previsoes: list[AnotacaoNLU],
    confiancas: list[float],
    *,
    risco_maximo_indevidas: float = 0.05,
    risco_maximo_cadeia: float | None = None,
    candidatos_tau: tuple[float, ...] = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95),
    candidatos_max_comp: tuple[int, ...] = (4, 3, 2, 1),
    acao_fallback: Literal["clarificar", "abster"] = "clarificar",
    criterio_indevidas: Literal["estrito", "operacional"] = "estrito",
    preservar_classes_seguras_baixa_confianca: bool | None = None,
) -> dict:
    """Seleciona política seletiva maximizando cobertura sob os tetos de risco."""
    if preservar_classes_seguras_baixa_confianca is not None and not isinstance(
        preservar_classes_seguras_baixa_confianca, bool
    ):
        raise ValueError("preservar_classes_seguras_baixa_confianca deve ser booleano")
    for nome, valor in (
        ("risco_maximo_indevidas", risco_maximo_indevidas),
        ("risco_maximo_cadeia", risco_maximo_cadeia),
    ):
        if nome == "risco_maximo_cadeia" and valor is None:
            continue
        if (
            isinstance(valor, bool)
            or not isinstance(valor, (int, float))
            or not 0 <= valor <= 1
            or not isfinite(valor)
        ):
            raise ValueError(f"{nome} deve ser um número finito entre 0 e 1")
    if len(ouro) != len(previsoes) or len(ouro) != len(confiancas) or not ouro:
        raise ValueError("amostra de calibração seletiva inválida")
    if criterio_indevidas not in {"estrito", "operacional"}:
        raise ValueError("criterio_indevidas deve ser 'estrito' ou 'operacional'")
    chave_taxa = (
        "taxa_indevidas_operacionais_aceitos"
        if criterio_indevidas == "operacional"
        else "taxa_indevidas_aceitos"
    )
    chave_prec = (
        "precisao_cadeia_operacional_aceitos"
        if criterio_indevidas == "operacional"
        else "precisao_cadeia_aceitos"
    )
    pares = [(validar_anotacao(o), validar_anotacao(p)) for o, p in zip(ouro, previsoes, strict=True)]
    avaliados = []
    k5 = _versao_pares(pares) == "2.0.0"
    if k5 and criterio_indevidas == "operacional":
        raise ValueError("K5 exige critério estrito para calibração")
    elegiveis = []
    for max_comp in candidatos_max_comp:
        for tau in candidatos_tau:
            pol = PoliticaSeletivaNLU(
                limiar_confianca=tau,
                max_componentes_aceitos=max_comp,
                acao_fallback=acao_fallback,
                preservar_classes_seguras_baixa_confianca=preservar_classes_seguras_baixa_confianca,
            )
            res = _resumir_politica_seletiva(pares, confiancas, pol)
            avaliados.append(res)
            prec = res[chave_prec]
            risco_cadeia = (1.0 - prec) if prec is not None else 1.0
            if res["aceitos"] == 0 or res[chave_taxa] > risco_maximo_indevidas:
                continue
            if risco_maximo_cadeia is not None and risco_cadeia > risco_maximo_cadeia:
                continue
            elegiveis.append(res)

    if k5 and not elegiveis:
        return {"politica_selecionada": None, "criterios_atendidos": False,
                "resumo_selecionado": None, "candidatos_avaliados": avaliados}
    if elegiveis:
        escolhido = max(
            elegiveis,
            key=lambda r: (
                r["aceitos"],
                *((-r[chave_taxa], r[chave_prec] or 0.0,
                  r["politica"]["limiar_confianca"],
                  -r["politica"]["max_componentes_aceitos"]) if k5 else (
                r[chave_prec] or 0.0,
                -r[chave_taxa],
                -r["politica"]["max_componentes_aceitos"],
                r["politica"]["limiar_confianca"],
                )),
            ),
        )
        criterios_atendidos = True
    else:
        escolhido = min(
            avaliados,
            key=lambda r: (
                r[chave_taxa],
                (1.0 - r[chave_prec]) if r[chave_prec] is not None else 1.0,
                -r["aceitos"],
            ),
        )
        criterios_atendidos = False
    return {
        "politica_selecionada": escolhido["politica"],
        "criterios_atendidos": criterios_atendidos,
        "resumo_selecionado": escolhido,
        "candidatos_avaliados": avaliados,
    }


def avaliar_apresentacao(ouro: AnotacaoNLU, apresentacao: list[dict], *,
                         resultados_autorizados: dict[str, str]) -> dict:
    """Compara apresentação com o resolvedor puro e resultados externos permitidos.

    Não julga veracidade clínica nem interpreta prosa livre: qualquer desvio de
    conteúdo/estado (inclusive alegação causal acrescentada) reprova a fixture.
    """
    from epidemai.nlu.decodificacao_nlu import para_pedido_misto
    from epidemai.nlu.resolucao_mista import resolver_pedido
    pedido = para_pedido_misto(validar_anotacao(ouro))
    esperado = resolver_pedido(pedido, resultados=resultados_autorizados)
    return {"correta": apresentacao == esperado, "esperado": esperado,
            "limite": "Resultados são fornecidos e autorizados pelo chamador; não valida sua veracidade."}
