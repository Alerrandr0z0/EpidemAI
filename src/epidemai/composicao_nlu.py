"""Composição request-scoped da NLU; nenhuma dependência autoriza SQL."""
from dataclasses import dataclass, field
import json
import math
import threading
from typing import Any

from .config import settings
from .roteador import DecisaoRoteador, RotaIntencao, avaliar_requisicao, extrair_escopo


CONFIG_V6 = {
    "limite": 384, "orcamento_tokens": 4096, "cabecas_v5": True,
    "cabecas_v6": True, "usar_crf": True, "decodificacao_dag": True,
    "absorver_spans_ponte": True, "fallback_por_componente": True,
}
_lock = threading.Lock()
_servicos: dict[tuple, Any] = {}


def obter_servico_nlu():
    """Singleton por configuração; carregar somente sob demanda e offline."""
    cfg = settings
    config = json.loads(cfg.nlu_config.read_text()) if cfg.nlu_config else dict(CONFIG_V6)
    chave = (str(cfg.nlu_checkpoint), cfg.nlu_base, cfg.nlu_revisao,
             cfg.nlu_sha256, cfg.nlu_timeout, json.dumps(config, sort_keys=True))
    with _lock:
        if chave not in _servicos:
            from .nlu.servico import ServicoNLU
            _servicos[chave] = ServicoNLU(
                checkpoint=cfg.nlu_checkpoint, base=cfg.nlu_base,
                revisao=cfg.nlu_revisao, config=config,
                sha256_checkpoint=cfg.nlu_sha256, timeout=cfg.nlu_timeout,
            )
        return _servicos[chave]


@dataclass
class PlanoNLU:
    decisao: DecisaoRoteador
    validas: list = field(default_factory=list)
    invalidas: list = field(default_factory=list)


def compor_plano(pergunta, historico=None, *, preditor=None):
    from .nlu.contrato_nlu_unificado import validar_anotacao
    from .estado_conversacional import resolver_turno_com_historico
    from .resolvedor import resolver_consulta_analitica
    from .parametrizacao import parametrizar_span
    from .padroes_consulta import (
        _PADROES_DADOS, _PADROES_CONCEITUAIS, tem_intencao_conceitual_ou_documental,
    )
    from .extrasor_slots import normalizar_texto
    import re

    historico = historico or []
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
    rota_lexical = avaliar_requisicao(pergunta, historico).rota
    if (documental or rota_lexical == RotaIntencao.DOCUMENTAL) and not quantitativo:
        return PlanoNLU(DecisaoRoteador(
            RotaIntencao.DOCUMENTAL, extrair_escopo(pergunta), "documental_inequivoco"))
    usuarios = [m["content"] for m in historico if m.get("role") == "user" and m.get("content", "").strip()]
    resultado = (preditor or obter_servico_nlu()).predizer(pergunta, usuarios)
    decisao = DecisaoRoteador(RotaIntencao.DADOS, extrair_escopo(pergunta), "nlu_v6")
    plano = PlanoNLU(decisao)
    try:
        anotacao = validar_anotacao(resultado.anotacao)
        if anotacao.entrada.pergunta != pergunta or anotacao.entrada.historico != usuarios:
            raise ValueError("entrada NLU divergente")
    except (ValueError, TypeError, AttributeError):
        plano.invalidas.append((pergunta, ["estrutura NLU inválida; esclareça a consulta"]))
        return plano
    if anotacao.componentes:
        cursor = 0
        lacunas = []
        for componente in sorted(anotacao.componentes, key=lambda c: c.trecho.inicio):
            lacunas.append(pergunta[cursor:componente.trecho.inicio])
            cursor = componente.trecho.fim
        lacunas.append(pergunta[cursor:])
        # Somente pontuação e conectivos enumerados são neutros. Não remover
        # preposições, números ou negação: podem ser uma restrição omitida.
        for lacuna in lacunas:
            tokens = normalizar_texto(lacuna).split()
            if any(token not in {"e", "tambem"} for token in tokens):
                plano.invalidas.append((pergunta, [
                    "trecho significativo não coberto pela NLU; esclareça a consulta"]))
                return plano
    if not math.isfinite(resultado.confianca) or resultado.confianca < .75 or anotacao.esclarecimento:
        plano.invalidas.append((pergunta, [anotacao.esclarecimento or "baixa confiança; esclareça a consulta"]))
        return plano
    if len(anotacao.componentes) > 4:
        plano.invalidas.append((pergunta, ["mais de quatro componentes; esclareça a consulta"]))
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
        texto = c.trecho.texto
        if c.decisao != "executar":
            plano.invalidas.append((texto, [f"{c.decisao}: {texto}"]))
            continue
        if c.depende_de:
            plano.invalidas.append((texto, ["operação dependente não implementada; esclareça a coorte"]))
            continue
        decisao_componente = avaliar_requisicao(texto, historico)
        escopo = decisao_componente.escopo
        if decisao_componente.rota == RotaIntencao.FORA_DE_ESCOPO:
            plano.invalidas.append((texto, [decisao_componente.motivo]))
            continue
        if not escopo.elegivel_2a:
            plano.invalidas.append((texto, [escopo.motivo_inelegibilidade]))
            continue
        parametros_contextuais = parametrizar_span(texto, permitir_elipse=True)
        if historico_misto and parametros_contextuais.erro is None and (
            parametros_contextuais.limpar_tempo or (
                not parametros_contextuais.filtros.model_dump(exclude_defaults=True)
            )
        ):
            plano.invalidas.append((texto, ["contexto com múltiplas coortes; esclareça o recorte"]))
            continue
        spec, sobras, erro = resolver_consulta_analitica(texto)
        if historico_seguro:
            res = resolver_turno_com_historico(texto, historico_seguro)
            if res.eh_elipse or res.eh_continuacao or (
                parametros_contextuais.erro is None and parametros_contextuais.limpar_tempo
            ):
                spec, sobras = res.spec, res.sobras
        if spec is None or sobras:
            plano.invalidas.append((texto, sobras or [erro or "consulta requer esclarecimento"]))
        else:
            plano.validas.append((texto, spec))
    return plano
