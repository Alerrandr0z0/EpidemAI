"""Perda multitarefa, treino conjunto e calibração em desenvolvimento."""

from __future__ import annotations

import contextlib
from datetime import date
import math
import random
import re
import time
import unicodedata
from collections.abc import Callable

import torch
from torch.nn import functional as F

from epidemai.nlu.contrato_nlu_unificado import (
    AnotacaoNLU,
    EntradaNLU,
    decisoes_para_versao,
    validar_anotacao,
)
from epidemai.nlu.decodificacao_nlu import LimiaresNLU, extrair_spans
from epidemai.nlu.grafos_nlu import classificar_topologia_componentes
from epidemai.nlu.tokens_nlu import preparar_entrada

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


def _validar_opcoes_perda(
    pesos: dict[str, float] | None,
    label_smoothing_decisao: float,
    pos_weight_dependencia: float | None,
    label_smoothing_dependencia: float = 0.0,
    focal_gamma_dep: float | None = None,
    focal_alpha_dep: float | None = None,
) -> dict[str, float]:
    pesos_validos = validar_pesos_perda(pesos) if pesos is not None else {}
    for nome, valor in (
        ("label_smoothing_decisao", label_smoothing_decisao),
        ("label_smoothing_dependencia", label_smoothing_dependencia),
    ):
        if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not math.isfinite(valor) or not 0.0 <= valor < 1.0:
            raise ValueError(f"{nome} deve estar em [0, 1)")
    if pos_weight_dependencia is not None and (
        isinstance(pos_weight_dependencia, bool)
        or not isinstance(pos_weight_dependencia, (int, float))
        or not math.isfinite(pos_weight_dependencia)
        or pos_weight_dependencia <= 0
    ):
        raise ValueError("pos_weight_dependencia deve ser finito e positivo")
    if focal_gamma_dep is not None and (
        isinstance(focal_gamma_dep, bool)
        or not isinstance(focal_gamma_dep, (int, float))
        or not math.isfinite(focal_gamma_dep)
        or focal_gamma_dep < 0.0
    ):
        raise ValueError("focal_gamma_dep deve ser finito e >= 0")
    if focal_alpha_dep is not None and (
        isinstance(focal_alpha_dep, bool)
        or not isinstance(focal_alpha_dep, (int, float))
        or not math.isfinite(focal_alpha_dep)
        or not 0.0 < focal_alpha_dep < 1.0
    ):
        raise ValueError("focal_alpha_dep deve estar em (0, 1)")
    return pesos_validos


def _validar_formas_alvos_perda(
    bio: torch.Tensor,
    decisoes: torch.Tensor,
    dependencias: torch.Tensor,
    alvo_bio: torch.Tensor,
    alvo_decisao: torch.Tensor,
    alvo_dependencia: torch.Tensor,
    *,
    versao_contrato: str = "1.0.0",
) -> None:
    if alvo_bio.ndim != 1 or alvo_decisao.ndim != 1 or alvo_dependencia.ndim != 2:
        raise ValueError("alvos devem ter uma dimensão, exceto dependências")
    if bio.ndim != 2 or bio.shape[1] != 3 or bio.shape[0] != alvo_bio.shape[0]:
        raise ValueError("formas incompatíveis em bio")
    k = len(decisoes_para_versao(versao_contrato))
    if decisoes.ndim != 2 or decisoes.shape[1] != k or decisoes.shape[0] != alvo_decisao.shape[0]:
        raise ValueError("formas incompatíveis em decisões")
    if bool(((alvo_decisao != -100) & ((alvo_decisao < 0) | (alvo_decisao >= k))).any()):
        raise ValueError("alvo de decisão incompatível com versao_contrato")
    if (
        dependencias.ndim != 2
        or dependencias.shape[0] != dependencias.shape[1]
        or dependencias.shape != alvo_dependencia.shape
    ):
        raise ValueError("formas incompatíveis em dependências")


def _acumular_perdas_cabecas(
    bio: torch.Tensor,
    decisoes: torch.Tensor,
    dependencias: torch.Tensor,
    alvo_bio: torch.Tensor,
    alvo_decisao: torch.Tensor,
    alvo_dependencia: torch.Tensor,
    *,
    peso_bio_tensor: torch.Tensor | None,
    peso_decisao_tensor: torch.Tensor | None,
    label_smoothing_decisao: float,
    pos_weight_dependencia: float | None,
    label_smoothing_dependencia: float = 0.0,
    focal_gamma_dep: float | None = None,
    focal_alpha_dep: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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

    if dependencias.shape[0]:
        mascara = torch.ones_like(alvo_dependencia, dtype=torch.bool)
        mascara.fill_diagonal_(False)
        mascara &= alvo_dependencia != -100
        pos_weight_tensor = (
            torch.tensor(float(pos_weight_dependencia), dtype=dependencias.dtype, device=dependencias.device)
            if pos_weight_dependencia is not None
            else None
        )
        if label_smoothing_dependencia > 0.0:
            eps = float(label_smoothing_dependencia)
            alvo_dep_efetivo = torch.where(
                mascara,
                alvo_dependencia * (1.0 - eps) + 0.5 * eps,
                torch.zeros_like(alvo_dependencia),
            )
        else:
            alvo_dep_efetivo = alvo_dependencia
        perda_dependencia = F.binary_cross_entropy_with_logits(
            dependencias, alvo_dep_efetivo, reduction="none", pos_weight=pos_weight_tensor,
        )
        if focal_gamma_dep is not None or focal_alpha_dep is not None:
            probs = torch.sigmoid(dependencias)
            p_t = alvo_dep_efetivo * probs + (1.0 - alvo_dep_efetivo) * (1.0 - probs)
            fator = torch.ones_like(perda_dependencia)
            if focal_gamma_dep is not None and float(focal_gamma_dep) > 0.0:
                fator = fator * ((1.0 - p_t).clamp(min=0.0) ** float(focal_gamma_dep))
            if focal_alpha_dep is not None:
                alpha_pos = float(focal_alpha_dep)
                alpha_t = alvo_dep_efetivo * alpha_pos + (1.0 - alvo_dep_efetivo) * (1.0 - alpha_pos)
                fator = fator * alpha_t
            perda_dependencia = fator * perda_dependencia
        termo_dependencia = _media_mascarada(perda_dependencia, mascara)
    else:
        termo_dependencia = dependencias.sum() * 0.0
    return termo_bio, termo_decisao, termo_dependencia


def perda_multitarefa(
    saidas: dict[str, torch.Tensor],
    alvos: dict[str, torch.Tensor],
    *,
    versao_contrato: str = "1.0.0",
    pesos: dict[str, float] | None = None,
    pesos_classes_bio: tuple[float, float, float] | list[float] | None = None,
    pesos_classes_decisao: tuple[float, ...] | list[float] | None = None,
    label_smoothing_decisao: float = 0.0,
    label_smoothing_dependencia: float = 0.0,
    pos_weight_dependencia: float | None = None,
    focal_gamma_dep: float | None = None,
    focal_alpha_dep: float | None = None,
) -> torch.Tensor:
    """Soma ponderada das médias de BIO, decisão e dependências; desconhecido é mascarado."""
    pesos_validos = _validar_opcoes_perda(
        pesos,
        label_smoothing_decisao,
        pos_weight_dependencia,
        label_smoothing_dependencia,
        focal_gamma_dep=focal_gamma_dep,
        focal_alpha_dep=focal_alpha_dep,
    )
    bio, decisoes, dependencias = saidas["bio"], saidas["decisoes"], saidas["dependencias"]
    alvo_bio = alvos["bio"].long()
    alvo_decisao = alvos["decisoes"].long()
    alvo_dependencia = alvos["dependencias"].float()

    peso_bio_tensor = _validar_pesos_classe(
        pesos_classes_bio, 3, "pesos_classes_bio", dtype=bio.dtype, device=bio.device,
    )
    peso_decisao_tensor = _validar_pesos_classe(
        pesos_classes_decisao, len(decisoes_para_versao(versao_contrato)), "pesos_classes_decisao", dtype=decisoes.dtype, device=decisoes.device,
    )
    _validar_formas_alvos_perda(bio, decisoes, dependencias, alvo_bio, alvo_decisao, alvo_dependencia,
                              versao_contrato=versao_contrato)
    termo_bio, termo_decisao, termo_dependencia = _acumular_perdas_cabecas(
        bio,
        decisoes,
        dependencias,
        alvo_bio,
        alvo_decisao,
        alvo_dependencia,
        peso_bio_tensor=peso_bio_tensor,
        peso_decisao_tensor=peso_decisao_tensor,
        label_smoothing_decisao=label_smoothing_decisao,
        pos_weight_dependencia=pos_weight_dependencia,
        label_smoothing_dependencia=label_smoothing_dependencia,
        focal_gamma_dep=focal_gamma_dep,
        focal_alpha_dep=focal_alpha_dep,
    )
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


def _pad_token_id_modelo(modelo) -> int:
    config = getattr(getattr(modelo, "encoder", None), "config", None)
    pad_id = getattr(config, "pad_token_id", None) if config is not None else None
    return int(pad_id) if isinstance(pad_id, int) and not isinstance(pad_id, bool) else 0


def _contexto_amp(dispositivo: torch.device, usar_amp: bool):
    if not (usar_amp and dispositivo.type == "cuda"):
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.amp.autocast("cuda", dtype=dtype)


def _finalizar_passo(
    modelo,
    otimizador,
    *,
    clip_grad_norm: float | None = None,
    scheduler=None,
    scaler=None,
) -> None:
    if scaler is not None:
        scaler.unscale_(otimizador)
    if clip_grad_norm is not None:
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), float(clip_grad_norm))
    if scaler is not None:
        scaler.step(otimizador)
        scaler.update()
    else:
        otimizador.step()
    if scheduler is not None:
        scheduler.step()
    otimizador.zero_grad(set_to_none=True)


def _validar_fracoes_e_clip_epoca(
    jitter_spans: float,
    p_spans_previstos: float,
    clip_grad_norm: float | None,
) -> None:
    for nome, valor, fechado in (
        ("jitter_spans", jitter_spans, False),
        ("p_spans_previstos", p_spans_previstos, True),
    ):
        if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not math.isfinite(valor):
            raise ValueError(f"{nome} inválido")
        dentro = 0.0 <= valor <= 1.0 if fechado else 0.0 <= valor < 1.0
        if not dentro:
            raise ValueError(f"{nome} deve estar em [0, 1{']' if fechado else ')'}")
    if clip_grad_norm is not None and (
        isinstance(clip_grad_norm, bool)
        or not isinstance(clip_grad_norm, (int, float))
        or not math.isfinite(clip_grad_norm)
        or clip_grad_norm <= 0
    ):
        raise ValueError("clip_grad_norm deve ser finito e positivo")


def _validar_parametros_epoca(
    exemplos: list[dict],
    acumulacao: int,
    tamanho_lote: int,
    usar_amp: bool,
    jitter_spans: float,
    p_spans_previstos: float,
    semente_jitter: int,
    clip_grad_norm: float | None,
    pesos_perda: dict[str, float] | None,
) -> None:
    for nome_int, valor_int in (("acumulacao", acumulacao), ("tamanho_lote", tamanho_lote)):
        if isinstance(valor_int, bool) or not isinstance(valor_int, int) or valor_int < 1:
            raise ValueError(f"{nome_int.replace('acumulacao', 'acumulação')} deve ser inteiro >= 1")
    if not isinstance(usar_amp, bool):
        raise ValueError("usar_amp deve ser booleano")
    if isinstance(semente_jitter, bool) or not isinstance(semente_jitter, int):
        raise ValueError("semente_jitter deve ser inteiro")
    _validar_fracoes_e_clip_epoca(jitter_spans, p_spans_previstos, clip_grad_norm)
    if pesos_perda is not None:
        validar_pesos_perda(pesos_perda)
    if not exemplos:
        raise ValueError("treino vazio")


def _preparar_supervisao_passo(exemplo: dict, dispositivo: torch.device) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    entradas = {chave: exemplo[chave].to(dispositivo) for chave in ("input_ids", "attention_mask", "ordem_global")}
    alvos = {chave: valor.to(dispositivo) for chave, valor in exemplo["alvos"].items()}
    mascara_dep = alvos["dependencias"] != -100
    mascara_dep.fill_diagonal_(False)
    if not ((alvos["bio"] != -100).any() or (alvos["decisoes"] != -100).any() or mascara_dep.any()):
        raise ValueError("exemplo sem supervisão")
    return entradas, alvos


_RE_DATA_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_RE_DATA_BR = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")
_RE_ANO_4 = re.compile(r"\b((?:19|20)\d{2})\b")
_MESES_PT = {
    "janeiro": 1, "fevereiro": 2, "março": 3, "marco": 3, "abril": 4,
    "maio": 5, "junho": 6, "julho": 7, "agosto": 8,
    "setembro": 9, "outubro": 10, "novembro": 11, "dezembro": 12,
}
_RE_MES_ANO = re.compile(
    r"\b(" + "|".join(_MESES_PT) + r")\s+(?:de\s+)?((?:19|20)\d{2})\b",
    re.IGNORECASE,
)


def _rotulo_temporal_texto(texto: str, dt_ref: date) -> int:
    """Classifica trecho em {0: passado, 1: corrente, 2: futuro, 3: atemporal}."""
    datas: list[date] = []
    for m in _RE_DATA_ISO.finditer(texto):
        try:
            datas.append(date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            pass
    for m in _RE_DATA_BR.finditer(texto):
        try:
            datas.append(date(int(m.group(3)), int(m.group(2)), int(m.group(1))))
        except ValueError:
            pass
    if datas:
        alvo = max(datas)
        return 0 if alvo < dt_ref else (1 if alvo == dt_ref else 2)
    meses = [
        (int(m.group(2)), _MESES_PT[m.group(1).lower()])
        for m in _RE_MES_ANO.finditer(texto)
    ]
    if meses:
        alvo_ym = max(meses)
        ref_ym = (dt_ref.year, dt_ref.month)
        return 0 if alvo_ym < ref_ym else (1 if alvo_ym == ref_ym else 2)
    anos = [int(m.group(1)) for m in _RE_ANO_4.finditer(texto)]
    if anos:
        alvo_ano = max(anos)
        return 0 if alvo_ano < dt_ref.year else (1 if alvo_ano == dt_ref.year else 2)
    return 3


def _extrair_contexto_temporal(
    exemplo: dict,
) -> tuple[tuple[int, int] | None, torch.Tensor | None]:
    tokens = exemplo.get("tokens")
    ouro = exemplo.get("ouro")
    if not isinstance(tokens, dict) or "mapa_tokens" not in tokens or ouro is None:
        return None, None
    dt_itens = [
        item
        for bloco in tokens["mapa_tokens"]
        for item in bloco
        if item is not None and item.get("fonte") == "data_referencia"
    ]
    if not dt_itens:
        return None, None
    dt_itens.sort(key=lambda item: item["global"])
    span_dt = (dt_itens[0]["global"], dt_itens[-1]["global"] + 1)
    dt_texto = "".join(item.get("texto", "") for item in dt_itens)
    m_iso = _RE_DATA_ISO.search(dt_texto)
    if m_iso is None:
        return None, None
    try:
        dt_ref = date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
    except ValueError:
        return None, None
    componentes = sorted(ouro.componentes, key=lambda c: (c.trecho.inicio, c.trecho.fim))
    if len(componentes) != len(exemplo.get("spans", [])):
        return None, None
    rotulos = [_rotulo_temporal_texto(comp.trecho.texto, dt_ref) for comp in componentes]
    return span_dt, torch.tensor(rotulos, dtype=torch.long)


def _grupo_vrex_exemplo(exemplo: dict) -> str:
    if isinstance(exemplo.get("grupo_vrex"), str) and exemplo["grupo_vrex"].strip():
        return exemplo["grupo_vrex"].strip()
    ouro = exemplo.get("ouro")
    if ouro is None:
        return "padrao"
    topo = classificar_topologia_componentes(ouro.componentes, esclarecimento=ouro.esclarecimento)
    if topo == "unico" and ouro.componentes:
        return f"unico:{ouro.componentes[0].decisao}"
    return f"{topo}:{len(ouro.componentes)}"


def _grupo_dro_macro(exemplo: dict) -> str:
    ouro = exemplo.get("ouro")
    if ouro is None or not ouro.componentes:
        return "vazio"
    if len(ouro.componentes) == 1:
        return f"1c:{ouro.componentes[0].decisao}"
    topo = classificar_topologia_componentes(ouro.componentes, esclarecimento=ouro.esclarecimento)
    return f"{min(4, len(ouro.componentes))}c:{topo}"


def _perda_consistencia_rdrop(
    saidas_1: dict[str, torch.Tensor],
    saidas_2: dict[str, torch.Tensor],
    alvos: dict[str, torch.Tensor],
) -> torch.Tensor:
    dec1 = saidas_1["decisoes"].float()
    dec2 = saidas_2["decisoes"].float()
    termo_total = dec1.sum() * 0.0
    if dec1.shape[0] > 0:
        masc_dec = alvos["decisoes"].to(dec1.device) != -100
        if bool(masc_dec.any()):
            lp1 = F.log_softmax(dec1[masc_dec], dim=-1)
            lp2 = F.log_softmax(dec2[masc_dec], dim=-1)
            kl_dec = 0.5 * (
                (lp1.exp() * (lp1 - lp2)).sum(dim=-1) + (lp2.exp() * (lp2 - lp1)).sum(dim=-1)
            )
            termo_total = termo_total + kl_dec.mean()
    dep1 = saidas_1["dependencias"].float()
    dep2 = saidas_2["dependencias"].float()
    n_s = dep1.shape[0]
    if n_s >= 2:
        masc_dep = ~torch.eye(n_s, dtype=torch.bool, device=dep1.device)
        masc_dep &= alvos["dependencias"].to(dep1.device) != -100
        if bool(masc_dep.any()):
            z1 = dep1[masc_dep]
            z2 = dep2[masc_dep]
            kl_dep = 0.5 * ((torch.sigmoid(z1) - torch.sigmoid(z2)) * (z1 - z2))
            termo_total = termo_total + kl_dep.mean()
    return termo_total


def _perda_supcon_spans(
    embeddings: torch.Tensor,
    alvos: torch.Tensor,
    *,
    temperatura: float = 0.15,
) -> torch.Tensor:
    """Perda contrastiva supervisionada (SupCon) sobre embeddings L2-normalizados de spans."""
    validos = alvos != -100
    if int(validos.sum().item()) < 2:
        return embeddings.sum() * 0.0
    z = F.normalize(embeddings[validos].float(), dim=-1)
    y = alvos[validos]
    n = int(z.shape[0])
    logits = (z @ z.T) / float(temperatura)
    mask_self = torch.eye(n, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(mask_self, -1e9)
    log_prob = F.log_softmax(logits, dim=-1)
    mask_pos = (y.unsqueeze(0) == y.unsqueeze(1)) & (~mask_self)
    n_pos = mask_pos.sum(dim=-1)
    tem_pos = n_pos > 0
    if not bool(tem_pos.any()):
        return embeddings.sum() * 0.0
    soma_pos = log_prob.masked_fill(~mask_pos, 0.0).sum(dim=-1)
    return (-soma_pos[tem_pos] / n_pos[tem_pos].float()).mean()


def _calcular_perda_exemplo_nlu(
    modelo,
    exemplo: dict,
    dispositivo: torch.device,
    *,
    suporta_reuso: bool,
    kwargs_perda: dict,
    jitter_spans: float,
    p_spans_previstos: float,
    rng: random.Random,
    peso_relacao_temporal: float = 0.0,
    rdrop_alpha: float = 0.0,
    codificado: tuple[torch.Tensor, torch.Tensor] | None = None,
    preparado: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = None,
    coletar_embeddings_spans: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> torch.Tensor:
    if "ouro" in exemplo and exemplo["ouro"].versao != getattr(modelo, "versao_contrato", "1.0.0"):
        raise ValueError("versão dos alvos incompatível com modelo")
    entradas, alvos = preparado if preparado is not None else _preparar_supervisao_passo(exemplo, dispositivo)
    estados = None
    if codificado is not None:
        estados, bio = codificado
        if coletar_embeddings_spans is not None and exemplo["spans"] and hasattr(modelo, "prever_spans_e_embeddings"):
            saidas_sp, emb_sp = modelo.prever_spans_e_embeddings(estados, exemplo["spans"])
            coletar_embeddings_spans.append((emb_sp, alvos["decisoes"]))
            saidas = {"bio": bio, **saidas_sp}
        else:
            saidas = {"bio": bio, **modelo.prever_spans(estados, exemplo["spans"])}
    elif suporta_reuso:
        estados, bio = modelo.codificar_tokens(**entradas)
        if coletar_embeddings_spans is not None and exemplo["spans"] and hasattr(modelo, "prever_spans_e_embeddings"):
            saidas_sp, emb_sp = modelo.prever_spans_e_embeddings(estados, exemplo["spans"])
            coletar_embeddings_spans.append((emb_sp, alvos["decisoes"]))
            saidas = {"bio": bio, **saidas_sp}
        else:
            saidas = {"bio": bio, **modelo.prever_spans(estados, exemplo["spans"])}
    else:
        saidas = modelo(**entradas, spans=exemplo["spans"])
    perda = perda_multitarefa(saidas, alvos, **kwargs_perda)

    if rdrop_alpha > 0.0 and getattr(modelo, "training", False) and exemplo["spans"]:
        if estados is not None and hasattr(modelo, "prever_spans"):
            saidas_2 = {"bio": saidas["bio"], **modelo.prever_spans(estados, exemplo["spans"])}
        else:
            saidas_2 = modelo(**entradas, spans=exemplo["spans"])
        perda = perda + float(rdrop_alpha) * _perda_consistencia_rdrop(saidas, saidas_2, alvos)

    if (
        peso_relacao_temporal > 0.0
        and estados is not None
        and exemplo["spans"]
        and getattr(modelo, "cabecas_v7", False)
        and hasattr(modelo, "prever_relacao_temporal")
    ):
        span_dt, alvos_temp = _extrair_contexto_temporal(exemplo)
        if span_dt is not None and alvos_temp is not None and alvos_temp.numel():
            logits_temp = modelo.prever_relacao_temporal(estados, span_dt, exemplo["spans"])
            perda = perda + float(peso_relacao_temporal) * F.cross_entropy(
                logits_temp, alvos_temp.to(dispositivo), ignore_index=-100
            )

    def _rodar_spans(spans_alt: list[tuple[int, int]]) -> dict[str, torch.Tensor]:
        if (codificado is not None or suporta_reuso) and estados is not None:
            return {"bio": saidas["bio"], **modelo.prever_spans(estados, spans_alt)}
        return modelo(**entradas, spans=spans_alt)

    if jitter_spans > 0.0 and exemplo["spans"]:
        spans_jitter = _perturbar_spans_pergunta(exemplo["spans"], exemplo.get("tokens", exemplo), rng)
        if spans_jitter != exemplo["spans"]:
            perda_jitter = perda_multitarefa(_rodar_spans(spans_jitter), alvos, **kwargs_perda)
            perda = (1.0 - float(jitter_spans)) * perda + float(jitter_spans) * perda_jitter

    if p_spans_previstos > 0.0 and "ouro" in exemplo and "tokens" in exemplo:
        try:
            spans_prev = extrair_spans(
                exemplo["ouro"].entrada, exemplo["tokens"], saidas["bio"].detach().float(), _LIMIAR_SPANS_PREVISTOS,
            )
        except ValueError:
            spans_prev = []
        if spans_prev and spans_prev != exemplo["spans"]:
            alvos_prev = alinhar_alvos_spans_previstos(spans_prev, exemplo["spans"], alvos)
            if (alvos_prev["decisoes"] != -100).any():
                perda_prev = perda_multitarefa(_rodar_spans(spans_prev), alvos_prev, **kwargs_perda)
                alpha = 0.5 * float(p_spans_previstos)
                perda = (1.0 - alpha) * perda + alpha * perda_prev

    if not torch.isfinite(perda):
        raise ValueError("perda de treino não finita")
    return perda


def _atualizar_pesos_group_dro(
    lote: list[dict],
    perdas_float: list[float],
    estado_group_dro: dict[str, float],
    eta: float,
) -> list[float]:
    """Atualiza pesos Group DRO sem colapsar grupos raros ausentes do mini-lote."""
    grupos_lote = [_grupo_dro_macro(ex) for ex in lote]
    if not grupos_lote:
        return []
    base_init = (sum(estado_group_dro.values()) / len(estado_group_dro)) if estado_group_dro else 1.0
    por_grupo: dict[str, list[float]] = {}
    for g, perda_val in zip(grupos_lote, perdas_float, strict=True):
        if g not in estado_group_dro:
            estado_group_dro[g] = base_init
        por_grupo.setdefault(g, []).append(perda_val)
    medias_lote = {
        g: min(10.0, max(0.0, sum(vals) / len(vals)))
        for g, vals in por_grupo.items()
    }
    media_centro = (
        sum(medias_lote.values()) / len(medias_lote)
        if len(medias_lote) > 1
        else next(iter(medias_lote.values()), 0.0)
    )
    for g, media_g in medias_lote.items():
        delta = max(-10.0, min(10.0, float(eta) * (media_g - media_centro)))
        estado_group_dro[g] *= math.exp(delta)
    n_grupos = max(1, len(estado_group_dro))
    soma = sum(max(1e-8, v) for v in estado_group_dro.values())
    eps = 0.05
    for g in list(estado_group_dro):
        q_norm = max(1e-8, estado_group_dro[g]) / soma
        estado_group_dro[g] = (1.0 - eps) * q_norm + eps / n_grupos
    soma_final = sum(estado_group_dro.values())
    if soma_final > 0.0:
        for g in list(estado_group_dro):
            estado_group_dro[g] /= soma_final
    return [min(4.0, max(0.25, estado_group_dro[g] * n_grupos)) for g in grupos_lote]


def construir_epoca_estratificada(
    treino: list[dict],
    *,
    alpha: float | None = None,
    semente: int = 0,
) -> list[dict]:
    """Ordena época com reamostragem por temperatura ``|G|^alpha`` mantendo ``len(treino)``."""
    n_total = len(treino)
    if n_total <= 1:
        return list(treino)
    rng = random.Random(semente)
    if alpha is None or float(alpha) >= 0.999:
        copia = list(treino)
        rng.shuffle(copia)
        return copia
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or alpha_f <= 0.0 or alpha_f > 1.0:
        raise ValueError("amostragem_grupo_alpha deve estar em (0, 1]")

    por_grupo: dict[str, list[int]] = {}
    for idx, ex in enumerate(treino):
        por_grupo.setdefault(_grupo_dro_macro(ex), []).append(idx)
    grupos = sorted(por_grupo)
    pesos = {g: len(por_grupo[g]) ** alpha_f for g in grupos}
    soma_pesos = sum(pesos.values())
    piso = 1 if n_total >= len(grupos) else 0
    cotas = {g: max(piso, int(round(n_total * pesos[g] / soma_pesos))) for g in grupos}
    diff = n_total - sum(cotas.values())
    if diff > 0:
        ordem = sorted(grupos, key=lambda g: (cotas[g], g))
        for i in range(diff):
            cotas[ordem[i % len(ordem)]] += 1
    elif diff < 0:
        ordem = sorted(grupos, key=lambda g: (-cotas[g], g))
        restante = -diff
        i = 0
        while restante > 0 and i < len(ordem) * max(2, n_total):
            g = ordem[i % len(ordem)]
            if cotas[g] > piso:
                cotas[g] -= 1
                restante -= 1
            i += 1

    listas_grupos: list[list[int]] = []
    for g in grupos:
        idxs = list(por_grupo[g])
        rng.shuffle(idxs)
        alvo_g = cotas[g]
        if alvo_g <= len(idxs):
            sel = idxs[:alvo_g]
        else:
            sel = list(idxs)
            while len(sel) < alvo_g:
                extra = list(idxs)
                rng.shuffle(extra)
                sel.extend(extra[: alvo_g - len(sel)])
        listas_grupos.append(sel)

    combinados = [
        ((pos + rng.uniform(0.0, 0.5)) / max(1, len(sel)), idx_ex)
        for sel in listas_grupos
        for pos, idx_ex in enumerate(sel)
    ]
    combinados.sort(key=lambda par: par[0])
    return [treino[idx_ex] for _, idx_ex in combinados[:n_total]]


def anexar_tokens_ascii_mahalanobis(
    exemplos: list[dict],
    tokenizer,
    *,
    limite: int,
    orcamento_tokens: int,
    datas_referencia: dict[str, str] | None = None,
    usar_data_referencia: bool = False,
    quebrar_digitos_datas: bool = False,
) -> int:
    """Anexa ``tokens_ascii`` (pergunta sem diacríticos) para robustez de Mahalanobis OOD."""
    anexados = 0
    for ex in exemplos:
        ouro = ex.get("ouro")
        if ouro is None:
            continue
        orig = ouro.entrada.pergunta
        sem_acento = unicodedata.normalize("NFKD", orig).encode("ascii", "ignore").decode("ascii")
        if sem_acento == orig or not sem_acento.strip():
            continue
        dt = datas_referencia.get(ouro.id) if (usar_data_referencia and datas_referencia) else None
        prep = preparar_entrada(
            EntradaNLU(pergunta=sem_acento, historico=ouro.entrada.historico),
            tokenizer,
            limite=limite,
            orcamento_tokens=orcamento_tokens,
            data_referencia=dt,
            quebrar_digitos_datas=quebrar_digitos_datas,
        )
        if not prep["excesso"]:
            ex["tokens_ascii"] = prep
            anexados += 1
    return anexados


def _executar_mini_lote_nlu(
    modelo,
    lote: list[dict],
    dispositivo: torch.device,
    *,
    suporta_reuso: bool,
    suporta_lote: bool,
    pad_token_id: int,
    kwargs_perda: dict,
    jitter_spans: float,
    p_spans_previstos: float,
    rng: random.Random,
    vrex_beta: float = 0.0,
    peso_relacao_temporal: float = 0.0,
    rdrop_alpha: float = 0.0,
    supcon_alpha: float = 0.0,
    supcon_temperatura: float = 0.15,
    group_dro_eta: float = 0.0,
    estado_group_dro: dict[str, float] | None = None,
) -> tuple[torch.Tensor, list[float]]:
    embs_lote: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if supcon_alpha > 0.0 else None
    if suporta_lote and len(lote) > 1:
        preparados = [_preparar_supervisao_passo(ex, dispositivo) for ex in lote]
        codificados = modelo.codificar_lote_tokens(
            [ent for ent, _ in preparados],
            pad_token_id=pad_token_id,
        )
        perdas_lote = [
            _calcular_perda_exemplo_nlu(
                modelo,
                ex,
                dispositivo,
                suporta_reuso=True,
                kwargs_perda=kwargs_perda,
                jitter_spans=jitter_spans,
                p_spans_previstos=p_spans_previstos,
                rng=rng,
                peso_relacao_temporal=peso_relacao_temporal,
                rdrop_alpha=rdrop_alpha,
                codificado=cod,
                preparado=prep,
                coletar_embeddings_spans=embs_lote,
            )
            for ex, prep, cod in zip(lote, preparados, codificados, strict=True)
        ]
    else:
        perdas_lote = [
            _calcular_perda_exemplo_nlu(
                modelo,
                ex,
                dispositivo,
                suporta_reuso=suporta_reuso,
                kwargs_perda=kwargs_perda,
                jitter_spans=jitter_spans,
                p_spans_previstos=p_spans_previstos,
                rng=rng,
                peso_relacao_temporal=peso_relacao_temporal,
                rdrop_alpha=rdrop_alpha,
                coletar_embeddings_spans=embs_lote,
            )
            for ex in lote
        ]
    perdas_stack = torch.stack(perdas_lote)
    perdas_float = [float(p.detach()) for p in perdas_lote]
    if group_dro_eta > 0.0 and lote:
        estado_efetivo = estado_group_dro if estado_group_dro is not None else {}
        pesos_lista = _atualizar_pesos_group_dro(lote, perdas_float, estado_efetivo, float(group_dro_eta))
        pesos_t = torch.tensor(pesos_lista, dtype=perdas_stack.dtype, device=perdas_stack.device)
        perda_media = (pesos_t * perdas_stack).sum() / pesos_t.sum().clamp(min=1e-12)
    else:
        perda_media = perdas_stack.mean()
    if supcon_alpha > 0.0 and embs_lote:
        emb_cat = torch.cat([e for e, _ in embs_lote], dim=0)
        y_cat = torch.cat([y for _, y in embs_lote], dim=0)
        perda_media = perda_media + float(supcon_alpha) * _perda_supcon_spans(
            emb_cat, y_cat, temperatura=float(supcon_temperatura)
        )
    if vrex_beta > 0.0 and len(perdas_lote) >= 2:
        por_grupo: dict[str, list[torch.Tensor]] = {}
        for ex, perda_ex in zip(lote, perdas_lote, strict=True):
            por_grupo.setdefault(_grupo_vrex_exemplo(ex), []).append(perda_ex)
        if len(por_grupo) >= 2:
            medias_grupo = torch.stack([torch.stack(vals).mean() for vals in por_grupo.values()])
            perda_media = perda_media + float(vrex_beta) * torch.var(medias_grupo, unbiased=False)
    return perda_media, perdas_float


def treinar_epoca_nlu(
    modelo,
    exemplos: list[dict],
    otimizador,
    *,
    acumulacao: int = 1,
    tamanho_lote: int = 1,
    usar_amp: bool = False,
    pesos_perda: dict[str, float] | None = None,
    pesos_classes_bio: tuple[float, float, float] | list[float] | None = None,
    pesos_classes_decisao: tuple[float, ...] | list[float] | None = None,
    label_smoothing_decisao: float = 0.0,
    label_smoothing_dependencia: float = 0.0,
    pos_weight_dependencia: float | None = None,
    focal_gamma_dep: float | None = None,
    focal_alpha_dep: float | None = None,
    vrex_beta: float = 0.0,
    peso_relacao_temporal: float = 0.0,
    rdrop_alpha: float = 0.0,
    supcon_alpha: float = 0.0,
    supcon_temperatura: float = 0.15,
    group_dro_eta: float = 0.0,
    estado_group_dro: dict[str, float] | None = None,
    jitter_spans: float = 0.0,
    p_spans_previstos: float = 0.0,
    semente_jitter: int = 0,
    clip_grad_norm: float | None = None,
    scheduler=None,
    prazo_monotonic: float | None = None,
    ao_passo: Callable[[int, int], None] | None = None,
) -> float:
    """Uma época com mini-lotes, acumulação e AMP opcional; preserva compatibilidade para tamanho_lote=1."""
    _validar_parametros_epoca(
        exemplos, acumulacao, tamanho_lote, usar_amp, jitter_spans, p_spans_previstos, semente_jitter, clip_grad_norm, pesos_perda,
    )
    for nome_nao_neg, val_nao_neg in (
        ("vrex_beta", vrex_beta),
        ("peso_relacao_temporal", peso_relacao_temporal),
        ("rdrop_alpha", rdrop_alpha),
        ("supcon_alpha", supcon_alpha),
        ("group_dro_eta", group_dro_eta),
    ):
        if isinstance(val_nao_neg, bool) or not isinstance(val_nao_neg, (int, float)) or not math.isfinite(val_nao_neg) or val_nao_neg < 0.0:
            raise ValueError(f"{nome_nao_neg} deve ser finito e >= 0")
    if (
        isinstance(supcon_temperatura, bool)
        or not isinstance(supcon_temperatura, (int, float))
        or not math.isfinite(supcon_temperatura)
        or supcon_temperatura <= 0.0
    ):
        raise ValueError("supcon_temperatura deve ser finita e > 0")
    modelo.train()
    dispositivo = next(modelo.parameters()).device
    otimizador.zero_grad(set_to_none=True)
    perdas: list[float] = []
    passos_lote = 0
    exemplos_vistos = 0
    rng = random.Random(semente_jitter)
    kwargs_perda = {
        "versao_contrato": getattr(modelo, "versao_contrato", "1.0.0"),
        "pesos": pesos_perda,
        "pesos_classes_bio": pesos_classes_bio,
        "pesos_classes_decisao": pesos_classes_decisao,
        "label_smoothing_decisao": label_smoothing_decisao,
        "label_smoothing_dependencia": label_smoothing_dependencia,
        "pos_weight_dependencia": pos_weight_dependencia,
        "focal_gamma_dep": focal_gamma_dep,
        "focal_alpha_dep": focal_alpha_dep,
    }
    suporta_reuso = hasattr(modelo, "codificar_tokens") and hasattr(modelo, "prever_spans")
    suporta_lote = hasattr(modelo, "codificar_lote_tokens") and hasattr(modelo, "prever_spans")
    pad_token_id = _pad_token_id_modelo(modelo)
    scaler = (
        torch.amp.GradScaler("cuda")
        if (usar_amp and dispositivo.type == "cuda" and not torch.cuda.is_bf16_supported())
        else None
    )

    total_exemplos = len(exemplos)
    for inicio in range(0, total_exemplos, tamanho_lote):
        if prazo_monotonic is not None and time.monotonic() > prazo_monotonic:
            raise TimeoutError("tempo limite excedido durante a época de treino")
        lote = exemplos[inicio : inicio + tamanho_lote]
        with _contexto_amp(dispositivo, usar_amp):
            perda_lote, perdas_float = _executar_mini_lote_nlu(
                modelo,
                lote,
                dispositivo,
                suporta_reuso=suporta_reuso,
                suporta_lote=suporta_lote,
                pad_token_id=pad_token_id,
                kwargs_perda=kwargs_perda,
                jitter_spans=jitter_spans,
                p_spans_previstos=p_spans_previstos,
                rng=rng,
                vrex_beta=float(vrex_beta),
                peso_relacao_temporal=float(peso_relacao_temporal),
                rdrop_alpha=float(rdrop_alpha),
                supcon_alpha=float(supcon_alpha),
                supcon_temperatura=float(supcon_temperatura),
                group_dro_eta=float(group_dro_eta),
                estado_group_dro=estado_group_dro,
            )
        escalada = perda_lote / acumulacao
        if scaler is not None:
            scaler.scale(escalada).backward()
        else:
            escalada.backward()
        perdas.extend(perdas_float)
        passos_lote += 1
        exemplos_vistos += len(lote)
        if passos_lote % acumulacao == 0:
            _finalizar_passo(
                modelo, otimizador, clip_grad_norm=clip_grad_norm, scheduler=scheduler, scaler=scaler,
            )
        if ao_passo is not None and (exemplos_vistos % 20 < len(lote) or exemplos_vistos == total_exemplos):
            ao_passo(exemplos_vistos, total_exemplos)

    resto = passos_lote % acumulacao
    if resto:
        if scaler is not None:
            scaler.unscale_(otimizador)
        fator = acumulacao / resto
        for grupo in otimizador.param_groups:
            for parametro in grupo["params"]:
                if parametro.grad is not None:
                    parametro.grad.mul_(fator)
        _finalizar_passo(
            modelo, otimizador, clip_grad_norm=clip_grad_norm, scheduler=scheduler, scaler=None,
        )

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


def _mapear_tokens_componentes(
    componentes: list, preparado: dict, *, pontuacao_terminal: bool = False,
) -> tuple[list[int], list[tuple[int, int]]]:
    import unicodedata

    mapa = sorted(
        (item for bloco in preparado["mapa_tokens"] for item in bloco if item is not None),
        key=lambda item: item["global"],
    )
    por_global = {item["global"]: item for item in mapa}
    pergunta = [item for item in mapa if item["fonte"] == "pergunta"]
    rotulos = [0] * len(mapa)
    spans: list[tuple[int, int]] = []
    for componente in componentes:
        inicio, fim = componente.trecho.inicio, componente.trecho.fim
        fim_token = fim
        if pontuacao_terminal:
            for item in pergunta:
                if inicio <= item["inicio"] < fim < item["fim"]:
                    sufixo = item["texto"][fim - item["inicio"]:]
                    if sufixo and all(unicodedata.category(c).startswith("P") for c in sufixo):
                        fim_token = item["fim"]
        indices = [item["global"] for item in pergunta if item["inicio"] >= inicio and item["fim"] <= fim]
        if fim_token != fim:
            indices = [item["global"] for item in pergunta if item["inicio"] >= inicio and item["fim"] <= fim_token]
            if any(c is not componente and c.trecho.inicio < fim_token and c.trecho.fim > fim
                   for c in componentes):
                raise ValueError(f"pontuação sobrepõe componente: {componente.id}")
        if not indices:
            raise ValueError(f"componente sem token alinhado: {componente.id}")
        if por_global[indices[0]]["inicio"] != inicio:
            raise ValueError(f"início desalinhado: {componente.id}")
        if por_global[indices[-1]]["fim"] != fim_token:
            raise ValueError(f"fim desalinhado: {componente.id}")
        if indices != list(range(indices[0], indices[-1] + 1)):
            raise ValueError(f"tokens não contíguos: {componente.id}")
        rotulos[indices[0]] = 1
        for indice in indices[1:]:
            rotulos[indice] = 2
        spans.append((indices[0], indices[-1] + 1))
    return rotulos, spans


def _construir_matriz_dependencias(componentes: list) -> torch.Tensor:
    indice_por_id = {componente.id: posicao for posicao, componente in enumerate(componentes)}
    dependencias = torch.zeros(len(componentes), len(componentes), dtype=torch.float32)
    for posicao, componente in enumerate(componentes):
        for dependencia in componente.depende_de:
            dependencias[posicao, indice_por_id[dependencia]] = 1.0
    return dependencias


def montar_exemplo(
    anotacao: AnotacaoNLU,
    tokenizer,
    *,
    limite: int,
    orcamento_tokens: int,
    data_referencia: str | None = None,
    quebrar_digitos_datas: bool = False,
) -> dict:
    """Converte uma anotação ouro em entrada do modelo e alvos mascarados."""
    anotacao = validar_anotacao(anotacao)
    preparado = preparar_entrada(
        anotacao.entrada,
        tokenizer,
        limite=limite,
        orcamento_tokens=orcamento_tokens,
        data_referencia=data_referencia,
        quebrar_digitos_datas=quebrar_digitos_datas,
    )
    if preparado["excesso"]:
        raise ValueError("exemplo excede o orçamento de tokens")

    componentes = sorted(anotacao.componentes, key=lambda c: (c.trecho.inicio, c.trecho.fim))
    rotulos, spans = _mapear_tokens_componentes(
        componentes, preparado,
        pontuacao_terminal=getattr(tokenizer, "epidemai_pontuacao_terminal", False),
    )
    alvos = {
        "bio": torch.tensor(rotulos, dtype=torch.long),
        "decisoes": torch.tensor([decisoes_para_versao(anotacao.versao).index(c.decisao) for c in componentes], dtype=torch.long),
        "dependencias": _construir_matriz_dependencias(componentes),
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
