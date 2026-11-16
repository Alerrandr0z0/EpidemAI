"""Métricas experimentais; nenhuma função executa ou escolhe um modelo."""

from .canon_trecho_nlu import chave_canonica
from .contrato_nlu_unificado import DECISOES, AnotacaoNLU, EntradaNLU, validar_anotacao
from .precisao_avaliacao import intervalo_wilson


def _escore(tp: int, fp: int, fn: int) -> dict:
    precisao = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "precisao": precisao, "recall": recall, "f1": f1}


def _chave(componente):
    trecho = componente.trecho
    return (trecho.fonte, trecho.inicio, trecho.fim)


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
    decisoes = {d: {"total": 0, "acertos": 0, "associados": 0, "acertos_associados": 0} for d in DECISOES}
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
    return {
        **bruto,
        "canonico": canonico,
        **tolerante,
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
                versao="1.0.0", id="falha-tecnica", familia_id="nao-atribuida",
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
        associado = next((c for c in previsto.componentes if _chave(c) == _chave(indice)), None)
        registros.append({"familia_id": original.familia_id, "componente_indice": indice.id,
                          "decisao_ouro": indice.decisao,
                          "decisao_prevista": associado.decisao if associado is not None else None,
                          "peso": 1})
    primario = relatorio_recall_independente(registros)
    secundario = avaliar_pedidos(verdadeiros, previstos)
    # O avaliador estrutural considera duas decomposições vazias equivalentes;
    # uma falha técnica representada como vazio não pode virar acerto global.
    cadeia = secundario["cadeia_exata"]
    cadeia["acertos"] -= falhas_globais
    cadeia["taxa"] = cadeia["acertos"] / cadeia["total"] if cadeia["total"] else None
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


def relatorio_recall_independente(registros: list[dict], *, desenho: dict | None = None) -> dict:
    """Contagens e, opcionalmente, referência nominal sob desenho IID declarado."""
    classes = {d: {"total": 0, "acertos": 0} for d in DECISOES}
    if desenho is not None and (desenho.get("tipo") != "iid_familias_n_fixo"
                or desenho.get("indice_predefinido") is not True
                or desenho.get("rotulacao") not in {"ia_exploratoria", "humana"}
                or type(desenho.get("n_planejado")) is not int
                or desenho["n_planejado"] <= 0
                or desenho["n_planejado"] != len(registros)):
        raise ValueError("desenho incompatível ou amostra incompleta")
    familias = set()
    abstencoes = 0
    for registro in registros:
        familia = registro.get("familia_id")
        indice = registro.get("componente_indice")
        verdadeiro = registro.get("decisao_ouro")
        previsto = registro.get("decisao_prevista")
        peso = registro.get("peso")
        if not isinstance(familia, str) or not familia.strip() or familia in familias:
            raise ValueError("família inválida ou duplicada")
        if not isinstance(indice, str) or not indice.strip():
            raise ValueError("componente-índice obrigatório")
        if verdadeiro not in DECISOES or (previsto is not None and previsto not in DECISOES):
            raise ValueError("decisão inválida")
        if isinstance(peso, bool) or peso != 1:
            raise ValueError("Wilson simples não aceita pesos desiguais")
        familias.add(familia)
        classes[verdadeiro]["total"] += 1
        classes[verdadeiro]["acertos"] += int(previsto == verdadeiro)
        abstencoes += int(previsto is None)
    for valor in classes.values():
        n, k = valor["total"], valor["acertos"]
        valor.update({"recall": k / n if n else None,
                      "intervalo_wilson_referencia": intervalo_wilson(k, n, z=2.4977054744123737)
                          if desenho is not None and n else None,
                      "meta_618_atingida": n >= 618})
    return {"classes": classes, "abstencoes": abstencoes,
            "rotulacao": desenho["rotulacao"] if desenho else "nao_declarada",
            "confirmatorio_humano": False,
            "limitacoes": ["Wilson/Bonferroni nominal e aproximado, condicionado à independência declarada.",
                           "Metadados não provam independência nem correção dos rótulos; IA não é adjudicação humana."]}


def avaliar_apresentacao(ouro: AnotacaoNLU, apresentacao: list[dict], *,
                         resultados_autorizados: dict[str, str]) -> dict:
    """Compara apresentação com o resolvedor puro e resultados externos permitidos.

    Não julga veracidade clínica nem interpreta prosa livre: qualquer desvio de
    conteúdo/estado (inclusive alegação causal acrescentada) reprova a fixture.
    """
    from .decodificacao_nlu import para_pedido_misto
    from .resolucao_mista import resolver_pedido
    pedido = para_pedido_misto(validar_anotacao(ouro))
    esperado = resolver_pedido(pedido, resultados=resultados_autorizados)
    return {"correta": apresentacao == esperado, "esperado": esperado,
            "limite": "Resultados são fornecidos e autorizados pelo chamador; não valida sua veracidade."}
