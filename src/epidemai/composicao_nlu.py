"""Composição request-scoped da NLU; nenhuma dependência autoriza SQL."""
from dataclasses import dataclass, field
import math

from .nlu.fabrica import CONFIG_V6 as CONFIG_V6, obter_servico_nlu as obter_servico_nlu
from .roteador import DecisaoRoteador, RotaIntencao, extrair_escopo


@dataclass
class PlanoNLU:
    decisao: DecisaoRoteador
    validas: list = field(default_factory=list)
    invalidas: list = field(default_factory=list)


def _eh_documental_inequivoco(pergunta: str, historico: list, analise) -> bool:
    import re
    from .extrasor_slots import normalizar_texto
    from .padroes_consulta import (
        _PADROES_CONCEITUAIS, _PADROES_DADOS, tem_intencao_conceitual_ou_documental,
    )
    from .roteador import _avaliar_requisicao

    # O v6 não tem classe DOCUMENTAL. Preservar a política inequívoca
    # somente quando não há construção quantitativa no mesmo turno.
    t = normalizar_texto(pergunta)
    documental = tem_intencao_conceitual_ou_documental(pergunta)
    quantitativo = bool(re.search(
        r"\b(quantos|quantas|total|numero|percentual|porcentagem|proporcao|"
        r"distribuicao|ranking)\b", t)) or (
        bool(re.search(r"\b202\d\b", t)) and bool(re.search(r"casos?|obitos?|letalidade|uti", t)))
    if not any(re.search(p, t) for p in _PADROES_CONCEITUAIS):
        quantitativo = quantitativo or any(re.search(p, t) for p in _PADROES_DADOS)
    rota_lexical = _avaliar_requisicao(pergunta, historico, analise).rota
    return (documental or rota_lexical == RotaIntencao.DOCUMENTAL) and not quantitativo


def _tem_lacuna_significativa(pergunta: str, componentes: list) -> bool:
    from .extrasor_slots import normalizar_texto

    if not componentes:
        return False
    cursor = 0
    lacunas = []
    for componente in sorted(componentes, key=lambda c: c.trecho.inicio):
        lacunas.append(pergunta[cursor:componente.trecho.inicio])
        cursor = componente.trecho.fim
    lacunas.append(pergunta[cursor:])
    # Somente pontuação e conectivos enumerados são neutros. Não remover
    # preposições, números ou negação: podem ser uma restrição omitida.
    for lacuna in lacunas:
        if any(token not in {"e", "tambem"} for token in normalizar_texto(lacuna).split()):
            return True
    return False


def _validar_resultado_nlu(pergunta: str, usuarios: list[str], resultado, plano: PlanoNLU):
    from .nlu.contrato_nlu_unificado import validar_anotacao

    try:
        anotacao = validar_anotacao(resultado.anotacao)
        if anotacao.entrada.pergunta != pergunta or anotacao.entrada.historico != usuarios:
            raise ValueError("entrada NLU divergente")
    except (ValueError, TypeError, AttributeError):
        plano.invalidas.append((pergunta, ["estrutura NLU inválida; esclareça a consulta"]))
        return None
    if _tem_lacuna_significativa(pergunta, anotacao.componentes):
        plano.invalidas.append((pergunta, ["trecho significativo não coberto pela NLU; esclareça a consulta"]))
        return None
    if not math.isfinite(resultado.confianca) or resultado.confianca < .75 or anotacao.esclarecimento:
        plano.invalidas.append((pergunta, [anotacao.esclarecimento or "baixa confiança; esclareça a consulta"]))
        return None
    if len(anotacao.componentes) > 4:
        plano.invalidas.append((pergunta, ["mais de quatro componentes; esclareça a consulta"]))
        return None
    return anotacao


def _avaliar_componente_plano(
    c, *, historico: list, historico_misto: bool, historico_seguro: list | None, analise, plano: PlanoNLU,
) -> None:
    from .roteador import _avaliar_requisicao

    texto = c.trecho.texto
    if c.decisao != "executar":
        plano.invalidas.append((texto, [f"{c.decisao}: {texto}"]))
        return
    if c.depende_de:
        plano.invalidas.append((texto, ["operação dependente não implementada; esclareça a coorte"]))
        return
    decisao_componente = _avaliar_requisicao(texto, historico, analise)
    escopo = decisao_componente.escopo
    if decisao_componente.rota == RotaIntencao.FORA_DE_ESCOPO:
        plano.invalidas.append((texto, [decisao_componente.motivo]))
        return
    if not escopo.elegivel_2a:
        plano.invalidas.append((texto, [escopo.motivo_inelegibilidade]))
        return
    parametros_contextuais = analise.parametros(texto, True)
    if historico_misto and parametros_contextuais.erro is None and (
        parametros_contextuais.limpar_tempo or (
            not parametros_contextuais.filtros.model_dump(exclude_defaults=True)
        )
    ):
        plano.invalidas.append((texto, ["contexto com múltiplas coortes; esclareça o recorte"]))
        return
    spec, sobras, erro = analise.resolver(texto)
    if historico_seguro:
        res = analise.mesclar(texto, historico_seguro)
        if res.eh_elipse or res.eh_continuacao or (
            parametros_contextuais.erro is None and parametros_contextuais.limpar_tempo
        ):
            spec, sobras = res.spec, res.sobras
    if spec is None or sobras:
        plano.invalidas.append((texto, sobras or [erro or "consulta requer esclarecimento"]))
    else:
        plano.validas.append((texto, spec))


def compor_plano(pergunta, historico=None, *, preditor=None):
    import re
    from .analise_request import _AnaliseRequest

    historico = historico or []
    analise = _AnaliseRequest()
    if _eh_documental_inequivoco(pergunta, historico, analise):
        return PlanoNLU(DecisaoRoteador(
            RotaIntencao.DOCUMENTAL, extrair_escopo(pergunta), "documental_inequivoco"))
    usuarios = [m["content"] for m in historico if m.get("role") == "user" and m.get("content", "").strip()]
    resultado = (preditor or obter_servico_nlu()).predizer(pergunta, usuarios)
    decisao = DecisaoRoteador(RotaIntencao.DADOS, extrair_escopo(pergunta), "nlu_v6")
    plano = PlanoNLU(decisao)
    anotacao = _validar_resultado_nlu(pergunta, usuarios, resultado, plano)
    if anotacao is None:
        return plano
    if len(anotacao.componentes) == 1 and not decisao.escopo.elegivel_2a:
        plano.decisao = DecisaoRoteador(
            RotaIntencao.FORA_DE_ESCOPO, decisao.escopo,
            decisao.escopo.motivo_inelegibilidade or "fora_de_escopo")
        return plano
    # Histórico com múltiplos componentes não define coorte única herdável.
    historico_misto = any(
        re.search(r"[?;].*\w", m["content"]) for m in historico
        if m.get("role") == "user"
    )
    historico_seguro = historico if len(anotacao.componentes) == 1 and not historico_misto else None
    for c in anotacao.componentes:
        _avaliar_componente_plano(
            c, historico=historico, historico_misto=historico_misto,
            historico_seguro=historico_seguro, analise=analise, plano=plano,
        )
    return plano
