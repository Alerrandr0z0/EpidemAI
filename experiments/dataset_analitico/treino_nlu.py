"""Perda multitarefa, treino conjunto e calibração em desenvolvimento."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable

import torch
from torch.nn import functional as F

from .contrato_nlu_unificado import DECISOES, AnotacaoNLU, validar_anotacao
from .decodificacao_nlu import LimiaresNLU, extrair_spans
from .tokens_nlu import preparar_entrada

_LIMIAR_SPANS_PREVISTOS = LimiaresNLU(bio=0.45, decisao=0.0, dependencia=0.5, margem_dependencia=0.0)


_CHAVES_PESO = {"bio", "decisao", "dependencia"}


def validar_pesos_perda(pesos: dict[str, float], *, exigir_nao_vazio: bool = False) -> dict[str, float]:
    """Valida dicionário de pesos para as três parcelas da perda multitarefa."""
    if not isinstance(pesos, dict) or (exigir_nao_vazio and not pesos):
        raise ValueError("pesos de perda inválidos")
    if not set(pesos) <= _CHAVES_PESO:
        raise ValueError("pesos de perda inválidos")
    validados: dict[str, float] = {}
    for chave, valor in pesos.items():
        if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not math.isfinite(valor) or valor <= 0:
            raise ValueError("pesos de perda inválidos")
        validados[chave] = float(valor)
    return validados


def _media_mascarada(valores: torch.Tensor, mascara: torch.Tensor) -> torch.Tensor:
    if not bool(mascara.any()):
        return valores.sum() * 0.0
    return valores[mascara].mean()


def _validar_pesos_classe(
    valores, esperado: int, nome: str, *, dtype: torch.dtype, device: torch.device,
) -> torch.Tensor | None:
    if valores is None:
        return None
    lista = list(valores)
    if len(lista) != esperado or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0
        for v in lista
    ):
        raise ValueError(f"{nome} deve conter {esperado} números finitos positivos")
    return torch.tensor(lista, dtype=dtype, device=device)


def perda_multitarefa(
    saidas: dict[str, torch.Tensor],
    alvos: dict[str, torch.Tensor],
    *,
    pesos: dict[str, float] | None = None,
    pesos_classes_bio: tuple[float, float, float] | list[float] | None = None,
    pesos_classes_decisao: tuple[float, float, float, float] | list[float] | None = None,
    label_smoothing_decisao: float = 0.0,
    pos_weight_dependencia: float | None = None,
) -> torch.Tensor:
    """Soma ponderada das médias de BIO, decisão e dependências; desconhecido é mascarado."""
    pesos_validos = validar_pesos_perda(pesos) if pesos is not None else {}
    if (
        isinstance(label_smoothing_decisao, bool)
        or not isinstance(label_smoothing_decisao, (int, float))
        or not math.isfinite(label_smoothing_decisao)
        or not 0.0 <= label_smoothing_decisao < 1.0
    ):
        raise ValueError("label_smoothing_decisao deve estar em [0, 1)")
    if pos_weight_dependencia is not None and (
        isinstance(pos_weight_dependencia, bool)
        or not isinstance(pos_weight_dependencia, (int, float))
        or not math.isfinite(pos_weight_dependencia)
        or pos_weight_dependencia <= 0
    ):
        raise ValueError("pos_weight_dependencia deve ser finito e positivo")

    bio = saidas["bio"]
    decisoes = saidas["decisoes"]
    dependencias = saidas["dependencias"]
    alvo_bio = alvos["bio"].long()
    alvo_decisao = alvos["decisoes"].long()
    alvo_dependencia = alvos["dependencias"].float()

    peso_bio_tensor = _validar_pesos_classe(
        pesos_classes_bio, 3, "pesos_classes_bio", dtype=bio.dtype, device=bio.device,
    )
    peso_decisao_tensor = _validar_pesos_classe(
        pesos_classes_decisao, 4, "pesos_classes_decisao", dtype=decisoes.dtype, device=decisoes.device,
    )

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
        perda_bio = F.cross_entropy(
            bio, alvo_bio, weight=peso_bio_tensor, ignore_index=-100, reduction="none",
        )
        termo_bio = _media_mascarada(perda_bio, alvo_bio != -100)
    else:
        termo_bio = bio.sum() * 0.0

    if alvo_decisao.numel():
        perda_decisao = F.cross_entropy(
            decisoes,
            alvo_decisao,
            weight=peso_decisao_tensor,
            ignore_index=-100,
            reduction="none",
            label_smoothing=float(label_smoothing_decisao),
        )
        termo_decisao = _media_mascarada(perda_decisao, alvo_decisao != -100)
    else:
        termo_decisao = decisoes.sum() * 0.0

    quantidade = dependencias.shape[0]
    if quantidade:
        mascara = torch.ones_like(alvo_dependencia, dtype=torch.bool)
        mascara.fill_diagonal_(False)
        mascara &= alvo_dependencia != -100
        pos_weight_tensor = (
            torch.tensor(float(pos_weight_dependencia), dtype=dependencias.dtype, device=dependencias.device)
            if pos_weight_dependencia is not None
            else None
        )
        perda_dependencia = F.binary_cross_entropy_with_logits(
            dependencias, alvo_dependencia, reduction="none", pos_weight=pos_weight_tensor,
        )
        termo_dependencia = _media_mascarada(perda_dependencia, mascara)
    else:
        termo_dependencia = dependencias.sum() * 0.0

    return (
        pesos_validos.get("bio", 1.0) * termo_bio
        + pesos_validos.get("decisao", 1.0) * termo_decisao
        + pesos_validos.get("dependencia", 1.0) * termo_dependencia
    )


def _perturbar_spans_pergunta(
    spans: list[tuple[int, int]], tokens: dict, gerador: random.Random,
) -> list[tuple[int, int]]:
    """Perturba bordas de spans dentro da pergunta sem criar sobreposição."""
    if not spans:
        return []
    if "mapa_tokens" in tokens:
        pergunta = [
            item["global"]
            for bloco in tokens["mapa_tokens"]
            for item in bloco
            if item is not None and item.get("fonte") == "pergunta"
        ]
        if not pergunta:
            return list(spans)
        min_q, max_q = min(pergunta), max(pergunta) + 1
    else:
        ordem = tokens["ordem_global"]
        validos = ordem[ordem >= 0]
        if not validos.numel():
            return list(spans)
        min_q, max_q = int(validos.min().item()), int(validos.max().item()) + 1

    perturbados: list[tuple[int, int]] = []
    fim_anterior = min_q
    for idx, (inicio, fim) in enumerate(spans):
        limite_superior = spans[idx + 1][0] if idx + 1 < len(spans) else max_q
        novo_inicio, novo_fim = inicio, fim
        if fim - inicio >= 2:
            candidatos = [
                (inicio + delta, fim) for delta in (-1, 1)
            ] + [
                (inicio, fim + delta) for delta in (-1, 1)
            ]
            gerador.shuffle(candidatos)
            for cand_inicio, cand_fim in candidatos:
                if fim_anterior <= cand_inicio < cand_fim <= limite_superior:
                    novo_inicio, novo_fim = cand_inicio, cand_fim
                    break
        perturbados.append((novo_inicio, novo_fim))
        fim_anterior = novo_fim
    return perturbados


def alinhar_alvos_spans_previstos(
    spans_previstos: list[tuple[int, int]],
    spans_ouro: list[tuple[int, int]],
    alvos_ouro: dict[str, torch.Tensor],
    *,
    iou_minimo: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Alinha alvos de decisão e dependência de spans previstos aos spans ouro via IoU."""
    device = alvos_ouro["decisoes"].device
    quantidade = len(spans_previstos)
    alvos_decisao = torch.full((quantidade,), -100, dtype=torch.long, device=device)
    alvos_dep = torch.full((quantidade, quantidade), -100.0, dtype=torch.float32, device=device)
    casamentos: dict[int, int] = {}

    for p_idx, (ps, pe) in enumerate(spans_previstos):
        melhor_iou = 0.0
        melhor_g = None
        for g_idx, (gs, ge) in enumerate(spans_ouro):
            inter = max(0, min(pe, ge) - max(ps, gs))
            if inter == 0:
                continue
            uniao = (pe - ps) + (ge - gs) - inter
            iou = inter / uniao if uniao > 0 else 0.0
            if iou >= iou_minimo and iou > melhor_iou:
                melhor_iou = iou
                melhor_g = g_idx
        if melhor_g is not None:
            casamentos[p_idx] = melhor_g
            alvos_decisao[p_idx] = alvos_ouro["decisoes"][melhor_g]

    for p_i, g_i in casamentos.items():
        for p_j, g_j in casamentos.items():
            if p_i != p_j:
                alvos_dep[p_i, p_j] = alvos_ouro["dependencias"][g_i, g_j]

    return {
        "bio": torch.full_like(alvos_ouro["bio"], -100),
        "decisoes": alvos_decisao,
        "dependencias": alvos_dep,
    }


def _finalizar_passo(
    modelo,
    otimizador,
    *,
    clip_grad_norm: float | None = None,
    scheduler=None,
) -> None:
    if clip_grad_norm is not None:
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), float(clip_grad_norm))
    otimizador.step()
    if scheduler is not None:
        scheduler.step()
    otimizador.zero_grad(set_to_none=True)


def treinar_epoca_nlu(
    modelo,
    exemplos: list[dict],
    otimizador,
    *,
    acumulacao: int = 1,
    pesos_perda: dict[str, float] | None = None,
    pesos_classes_bio: tuple[float, float, float] | list[float] | None = None,
    pesos_classes_decisao: tuple[float, float, float, float] | list[float] | None = None,
    label_smoothing_decisao: float = 0.0,
    pos_weight_dependencia: float | None = None,
    jitter_spans: float = 0.0,
    p_spans_previstos: float = 0.0,
    semente_jitter: int = 0,
    clip_grad_norm: float | None = None,
    scheduler=None,
    prazo_monotonic: float | None = None,
    ao_passo: Callable[[int, int], None] | None = None,
) -> float:
    """Uma época com acumulação; a cauda parcial recebe o fator de correção."""
    if isinstance(acumulacao, bool) or not isinstance(acumulacao, int) or acumulacao < 1:
        raise ValueError("acumulação deve ser inteiro >= 1")
    if (
        isinstance(jitter_spans, bool)
        or not isinstance(jitter_spans, (int, float))
        or not math.isfinite(jitter_spans)
        or not 0.0 <= jitter_spans < 1.0
    ):
        raise ValueError("jitter_spans deve estar em [0, 1)")
    if (
        isinstance(p_spans_previstos, bool)
        or not isinstance(p_spans_previstos, (int, float))
        or not math.isfinite(p_spans_previstos)
        or not 0.0 <= p_spans_previstos <= 1.0
    ):
        raise ValueError("p_spans_previstos deve estar em [0, 1]")
    if isinstance(semente_jitter, bool) or not isinstance(semente_jitter, int):
        raise ValueError("semente_jitter deve ser inteiro")
    if clip_grad_norm is not None and (
        isinstance(clip_grad_norm, bool)
        or not isinstance(clip_grad_norm, (int, float))
        or not math.isfinite(clip_grad_norm)
        or clip_grad_norm <= 0
    ):
        raise ValueError("clip_grad_norm deve ser finito e positivo")
    if pesos_perda is not None:
        validar_pesos_perda(pesos_perda)
    if not exemplos:
        raise ValueError("treino vazio")

    modelo.train()
    dispositivo = next(modelo.parameters()).device
    otimizador.zero_grad(set_to_none=True)
    perdas: list[float] = []
    passos = 0
    rng = random.Random(semente_jitter)
    kwargs_perda = {
        "pesos": pesos_perda,
        "pesos_classes_bio": pesos_classes_bio,
        "pesos_classes_decisao": pesos_classes_decisao,
        "label_smoothing_decisao": label_smoothing_decisao,
        "pos_weight_dependencia": pos_weight_dependencia,
    }
    suporta_reuso = hasattr(modelo, "codificar_tokens") and hasattr(modelo, "prever_spans")

    total_exemplos = len(exemplos)
    for exemplo in exemplos:
        if prazo_monotonic is not None and time.monotonic() > prazo_monotonic:
            raise TimeoutError("tempo limite excedido durante a época de treino")
        entradas = {
            chave: exemplo[chave].to(dispositivo)
            for chave in ("input_ids", "attention_mask", "ordem_global")
        }
        alvos = {chave: valor.to(dispositivo) for chave, valor in exemplo["alvos"].items()}
        mascara_dep = alvos["dependencias"] != -100
        mascara_dep.fill_diagonal_(False)
        if not ((alvos["bio"] != -100).any() or (alvos["decisoes"] != -100).any() or mascara_dep.any()):
            raise ValueError("exemplo sem supervisão")
        estados = None
        if suporta_reuso:
            estados, bio = modelo.codificar_tokens(**entradas)
            saidas = {"bio": bio, **modelo.prever_spans(estados, exemplo["spans"])}
        else:
            saidas = modelo(**entradas, spans=exemplo["spans"])
        perda = perda_multitarefa(saidas, alvos, **kwargs_perda)

        def _rodar_spans(spans_alt: list[tuple[int, int]]) -> dict[str, torch.Tensor]:
            if suporta_reuso and estados is not None:
                return {"bio": saidas["bio"], **modelo.prever_spans(estados, spans_alt)}
            return modelo(**entradas, spans=spans_alt)

        if jitter_spans > 0.0 and exemplo["spans"]:
            spans_jitter = _perturbar_spans_pergunta(
                exemplo["spans"], exemplo.get("tokens", exemplo), rng,
            )
            if spans_jitter != exemplo["spans"]:
                saidas_jitter = _rodar_spans(spans_jitter)
                perda_jitter = perda_multitarefa(saidas_jitter, alvos, **kwargs_perda)
                perda = (1.0 - float(jitter_spans)) * perda + float(jitter_spans) * perda_jitter

        if p_spans_previstos > 0.0 and "ouro" in exemplo and "tokens" in exemplo:
            try:
                spans_prev = extrair_spans(
                    exemplo["ouro"].entrada, exemplo["tokens"], saidas["bio"].detach(), _LIMIAR_SPANS_PREVISTOS,
                )
            except ValueError:
                spans_prev = []
            if spans_prev and spans_prev != exemplo["spans"]:
                alvos_prev = alinhar_alvos_spans_previstos(spans_prev, exemplo["spans"], alvos)
                if (alvos_prev["decisoes"] != -100).any():
                    saidas_prev = _rodar_spans(spans_prev)
                    perda_prev = perda_multitarefa(saidas_prev, alvos_prev, **kwargs_perda)
                    alpha = 0.5 * float(p_spans_previstos)
                    perda = (1.0 - alpha) * perda + alpha * perda_prev

        if not torch.isfinite(perda):
            raise ValueError("perda de treino não finita")
        (perda / acumulacao).backward()
        perdas.append(float(perda.detach()))
        passos += 1
        if passos % acumulacao == 0:
            _finalizar_passo(modelo, otimizador, clip_grad_norm=clip_grad_norm, scheduler=scheduler)
        if ao_passo is not None and (passos % 20 == 0 or passos == total_exemplos):
            ao_passo(passos, total_exemplos)

    resto = passos % acumulacao
    if resto:
        fator = acumulacao / resto
        for grupo in otimizador.param_groups:
            for parametro in grupo["params"]:
                if parametro.grad is not None:
                    parametro.grad.mul_(fator)
        _finalizar_passo(modelo, otimizador, clip_grad_norm=clip_grad_norm, scheduler=scheduler)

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
