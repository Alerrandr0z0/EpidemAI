"""Perda multitarefa, treino conjunto e calibração em desenvolvimento."""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch.nn import functional as F

from .contrato_nlu_unificado import DECISOES, AnotacaoNLU, validar_anotacao
from .decodificacao_nlu import LimiaresNLU
from .tokens_nlu import preparar_entrada


def _media_mascarada(valores: torch.Tensor, mascara: torch.Tensor) -> torch.Tensor:
    if not bool(mascara.any()):
        return valores.sum() * 0.0
    return valores[mascara].mean()


def perda_multitarefa(saidas: dict[str, torch.Tensor], alvos: dict[str, torch.Tensor]) -> torch.Tensor:
    """Soma as médias de BIO, decisão e dependências; desconhecido é mascarado."""
    bio = saidas["bio"]
    decisoes = saidas["decisoes"]
    dependencias = saidas["dependencias"]
    alvo_bio = alvos["bio"].long()
    alvo_decisao = alvos["decisoes"].long()
    alvo_dependencia = alvos["dependencias"].float()

    if alvo_bio.ndim != 1 or alvo_decisao.ndim != 1 or alvo_dependencia.ndim != 2:
        raise ValueError("alvos devem ter uma dimensão, exceto dependências")
    if bio.ndim != 2 or bio.shape[1] != 3 or bio.shape[0] != alvo_bio.shape[0]:
        raise ValueError("formas incompatíveis em bio")
    if decisoes.ndim != 2 or decisoes.shape[1] != 4 or decisoes.shape[0] != alvo_decisao.shape[0]:
        raise ValueError("formas incompatíveis em decisões")
    if (
        dependencias.ndim != 2
        or dependencias.shape[0] != dependencias.shape[1]
        or dependencias.shape != alvo_dependencia.shape
    ):
        raise ValueError("formas incompatíveis em dependências")

    if alvo_bio.numel():
        perda_bio = F.cross_entropy(bio, alvo_bio, ignore_index=-100, reduction="none")
        termo_bio = _media_mascarada(perda_bio, alvo_bio != -100)
    else:
        termo_bio = bio.sum() * 0.0

    if alvo_decisao.numel():
        perda_decisao = F.cross_entropy(decisoes, alvo_decisao, ignore_index=-100, reduction="none")
        termo_decisao = _media_mascarada(perda_decisao, alvo_decisao != -100)
    else:
        termo_decisao = decisoes.sum() * 0.0

    quantidade = dependencias.shape[0]
    if quantidade:
        mascara = torch.ones_like(alvo_dependencia, dtype=torch.bool)
        mascara.fill_diagonal_(False)
        mascara &= alvo_dependencia != -100
        perda_dependencia = F.binary_cross_entropy_with_logits(
            dependencias, alvo_dependencia, reduction="none",
        )
        termo_dependencia = _media_mascarada(perda_dependencia, mascara)
    else:
        termo_dependencia = dependencias.sum() * 0.0

    return termo_bio + termo_decisao + termo_dependencia


def treinar_epoca_nlu(
    modelo, exemplos: list[dict], otimizador, *, acumulacao: int = 1,
) -> float:
    """Uma época com acumulação; a cauda parcial recebe o fator de correção."""
    if isinstance(acumulacao, bool) or not isinstance(acumulacao, int) or acumulacao < 1:
        raise ValueError("acumulação deve ser inteiro >= 1")
    if not exemplos:
        raise ValueError("treino vazio")

    modelo.train()
    dispositivo = next(modelo.parameters()).device
    otimizador.zero_grad(set_to_none=True)
    perdas: list[float] = []
    passos = 0

    for exemplo in exemplos:
        entradas = {
            chave: exemplo[chave].to(dispositivo)
            for chave in ("input_ids", "attention_mask", "ordem_global")
        }
        alvos = {chave: valor.to(dispositivo) for chave, valor in exemplo["alvos"].items()}
        mascara_dep = alvos["dependencias"] != -100
        mascara_dep.fill_diagonal_(False)
        if not ((alvos["bio"] != -100).any() or (alvos["decisoes"] != -100).any() or mascara_dep.any()):
            raise ValueError("exemplo sem supervisão")
        saidas = modelo(**entradas, spans=exemplo["spans"])
        perda = perda_multitarefa(saidas, alvos)
        if not torch.isfinite(perda):
            raise ValueError("perda de treino não finita")
        (perda / acumulacao).backward()
        perdas.append(float(perda.detach()))
        passos += 1
        if passos % acumulacao == 0:
            otimizador.step()
            otimizador.zero_grad(set_to_none=True)

    resto = passos % acumulacao
    if resto:
        fator = acumulacao / resto
        for grupo in otimizador.param_groups:
            for parametro in grupo["params"]:
                if parametro.grad is not None:
                    parametro.grad.mul_(fator)
        otimizador.step()
        otimizador.zero_grad(set_to_none=True)

    return sum(perdas) / len(perdas)


def calibrar_limiares(
    candidatos: list[LimiaresNLU], avaliar_dev: Callable[[LimiaresNLU], dict],
) -> LimiaresNLU:
    """Escolhe por menor execução indevida, maior cadeia exata e cobertura.

    A função só recebe uma avaliação de desenvolvimento; empates mantêm a
    ordem registrada dos candidatos.
    """
    if not candidatos:
        raise ValueError("é necessário ao menos um candidato")

    melhor_indice = None
    melhor_chave = None
    for indice, candidato in enumerate(candidatos):
        metricas = avaliar_dev(candidato)
        if not isinstance(metricas, dict):
            raise ValueError("avaliação de desenvolvimento deve ser objeto")
        try:
            execucoes = metricas["execucoes_indevidas"]
            cadeia = metricas["cadeia_exata"]
            cobertura = metricas["cobertura"]
        except KeyError as exc:
            raise ValueError(f"métrica ausente: {exc.args[0]}") from exc
        for nome, valor in (("execucoes_indevidas", execucoes), ("cadeia_exata", cadeia), ("cobertura", cobertura)):
            if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not math.isfinite(valor):
                raise ValueError(f"métrica inválida: {nome}")
        if execucoes < 0 or not 0 <= cadeia <= 1 or not 0 <= cobertura <= 1:
            raise ValueError("métricas fora do intervalo")
        chave = (execucoes, -cadeia, -cobertura, indice)
        if melhor_chave is None or chave < melhor_chave:
            melhor_chave = chave
            melhor_indice = indice

    assert melhor_indice is not None
    return candidatos[melhor_indice]


def montar_exemplo(
    anotacao: AnotacaoNLU, tokenizer, *, limite: int, orcamento_tokens: int,
) -> dict:
    """Converte uma anotação ouro em entrada do modelo e alvos mascarados."""
    anotacao = validar_anotacao(anotacao)
    preparado = preparar_entrada(
        anotacao.entrada, tokenizer, limite=limite, orcamento_tokens=orcamento_tokens,
    )
    if preparado["excesso"]:
        raise ValueError("exemplo excede o orçamento de tokens")

    mapa = [
        item
        for bloco in preparado["mapa_tokens"]
        for item in bloco
        if item is not None
    ]
    mapa.sort(key=lambda item: item["global"])
    por_global = {item["global"]: item for item in mapa}
    pergunta = [item for item in mapa if item["fonte"] == "pergunta"]

    componentes = sorted(anotacao.componentes, key=lambda c: (c.trecho.inicio, c.trecho.fim))
    rotulos = [0] * len(mapa)
    spans: list[tuple[int, int]] = []
    for componente in componentes:
        inicio = componente.trecho.inicio
        fim = componente.trecho.fim
        indices = [
            item["global"] for item in pergunta
            if item["inicio"] >= inicio and item["fim"] <= fim
        ]
        if not indices:
            raise ValueError(f"componente sem token alinhado: {componente.id}")
        if por_global[indices[0]]["inicio"] != inicio:
            raise ValueError(f"início desalinhado: {componente.id}")
        if por_global[indices[-1]]["fim"] != fim:
            raise ValueError(f"fim desalinhado: {componente.id}")
        if indices != list(range(indices[0], indices[-1] + 1)):
            raise ValueError(f"tokens não contíguos: {componente.id}")
        rotulos[indices[0]] = 1
        for indice in indices[1:]:
            rotulos[indice] = 2
        spans.append((indices[0], indices[-1] + 1))

    indice_por_id = {componente.id: posicao for posicao, componente in enumerate(componentes)}
    dependencias = torch.zeros(len(componentes), len(componentes), dtype=torch.float32)
    for posicao, componente in enumerate(componentes):
        for dependencia in componente.depende_de:
            dependencias[posicao, indice_por_id[dependencia]] = 1.0

    alvos = {
        "bio": torch.tensor(rotulos, dtype=torch.long),
        "decisoes": torch.tensor([DECISOES.index(c.decisao) for c in componentes], dtype=torch.long),
        "dependencias": dependencias,
    }
    return {
        "ouro": anotacao,
        "tokens": preparado,
        "input_ids": preparado["input_ids"],
        "attention_mask": preparado["attention_mask"],
        "ordem_global": preparado["ordem_global"],
        "spans": spans,
        "alvos": alvos,
    }
