"""Seleção e calibração no novo desenvolvimento, com checkpoint auditável."""

import copy
import gc
import json
import math
import os
import platform
import random
import re
import sys
import time
import unicodedata
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
from torch.nn import functional as F

from .avaliacao_nlu_unificado import (
    _associar_tolerante,
    _componente_desbloqueado_no_previsto,
    _fecho_transitivo_indices,
    avaliar_pedidos,
)
from epidemai.nlu.decodificacao_nlu import (
    LimiaresNLU,
    PoliticaSeletivaNLU,
    aplicar_politica_seletiva,
    calcular_confianca_saidas,
    calcular_distancia_knn,
    calcular_distancia_mahalanobis,
    calcular_energia_decisoes,
    extrair_embedding_pergunta,
)
from epidemai.nlu.contrato_nlu_unificado import decisoes_para_versao
from epidemai.nlu.inferencia_nlu import inferir_preparado
from .treino_nlu import (
    _grupo_dro_macro,
    calibrar_limiares,
    construir_epoca_estratificada,
    perda_multitarefa,
    treinar_epoca_nlu,
)

_RE_DFR_PERIODO = re.compile(
    r"\b(?:19|20)\d{2}\b|\b(?:janeiro|fevereiro|marco|abril|maio|junho|julho|agosto|"
    r"setembro|outubro|novembro|dezembro|hoje|ontem|amanha|ano|mes|trimestre|semestre|"
    r"ultima\s+semana|ultimo\s+mes|este\s+ano|esse\s+ano)\b|\bse\s*\d{1,2}\b|\d{1,2}/\d{1,2}",
    re.IGNORECASE,
)
_RE_DFR_LOCAL = re.compile(
    r"\b(?:acre|alagoas|amapa|amazonas|bahia|ceara|distrito\s+federal|espirito\s+santo|"
    r"goias|maranhao|mato\s+grosso|minas\s+gerais|para|paraiba|parana|pernambuco|piaui|"
    r"rio\s+de\s+janeiro|rio\s+grande|rondonia|roraima|santa\s+catarina|sao\s+paulo|"
    r"sergipe|tocantins|municipio|estado|capital|cidade|regiao|pais|brasil|"
    r"ac|al|ap|am|ba|ce|df|es|go|ma|mt|ms|mg|pa|pb|pr|pe|pi|rj|rn|rs|ro|rr|sc|sp|se|to)\b"
    r"|[a-z]/[A-Z]{2}\b",
    re.IGNORECASE,
)


def _celula_confundimento_span(texto: str, eh_multi: bool) -> tuple[bool, bool, bool, bool]:
    sem_acento = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")
    tem_acento = sem_acento != texto
    tem_periodo = bool(_RE_DFR_PERIODO.search(sem_acento))
    tem_local = bool(_RE_DFR_LOCAL.search(sem_acento))
    return (tem_periodo, tem_local, tem_acento, eh_multi)


def _extrair_features_dfr(
    modelo,
    treino: list[dict],
    *,
    tamanho_lote: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, list[tuple[bool, bool, bool, bool]]] | None:
    validos = [
        ex
        for ex in treino
        if ex.get("spans") and isinstance(ex.get("tokens"), dict) and "input_ids" in ex["tokens"] and not ex["tokens"].get("excesso")
    ]
    if not validos:
        return None
    modo = modelo.training
    modelo.eval()
    dispositivo = _dispositivo_modelo(modelo)
    feats: list[torch.Tensor] = []
    alvos: list[torch.Tensor] = []
    celulas: list[tuple[bool, bool, bool, bool]] = []
    try:
        with torch.no_grad():
            for pos in range(0, len(validos), max(1, tamanho_lote)):
                lote = validos[pos : pos + max(1, tamanho_lote)]
                if hasattr(modelo, "codificar_lote_tokens"):
                    tensores = [
                        {k: ex["tokens"][k].to(dispositivo) for k in ("input_ids", "attention_mask", "ordem_global")}
                        for ex in lote
                    ]
                    codificados = modelo.codificar_lote_tokens(tensores)
                else:
                    codificados = [
                        modelo.codificar_tokens(
                            **{k: ex["tokens"][k].to(dispositivo) for k in ("input_ids", "attention_mask", "ordem_global")}
                        )
                        for ex in lote
                    ]
                for ex, (estados, _) in zip(lote, codificados, strict=True):
                    reunidos = modelo._representar_spans(estados, ex["spans"]).detach().float().cpu()
                    y = ex["alvos"]["decisoes"].detach().long().cpu()
                    if reunidos.shape[0] != y.shape[0]:
                        continue
                    ouro = ex.get("ouro")
                    comps = sorted(ouro.componentes, key=lambda c: (c.trecho.inicio, c.trecho.fim)) if ouro is not None else []
                    eh_multi = len(ex["spans"]) > 1
                    for idx_s in range(reunidos.shape[0]):
                        yi = int(y[idx_s].item())
                        if yi < 0:
                            continue
                        txt = comps[idx_s].trecho.texto if idx_s < len(comps) else (ouro.entrada.pergunta if ouro else "")
                        feats.append(reunidos[idx_s])
                        alvos.append(y[idx_s])
                        celulas.append(_celula_confundimento_span(txt, eh_multi))
    finally:
        modelo.train(modo)
    if not feats:
        return None
    return torch.stack(feats, dim=0), torch.stack(alvos, dim=0), celulas


def _pesos_desconfundidos_intra_classe(
    alvos: torch.Tensor,
    celulas: list[tuple[bool, bool, bool, bool]],
) -> torch.Tensor:
    contagens: dict[int, dict[tuple[bool, bool, bool, bool], int]] = {}
    totais_cls: dict[int, int] = {}
    for y_t, cel in zip(alvos.tolist(), celulas, strict=True):
        y_i = int(y_t)
        contagens.setdefault(y_i, {})
        contagens[y_i][cel] = contagens[y_i].get(cel, 0) + 1
        totais_cls[y_i] = totais_cls.get(y_i, 0) + 1
    brutos = []
    for y_t, cel in zip(alvos.tolist(), celulas, strict=True):
        y_i = int(y_t)
        n_cls = totais_cls[y_i]
        n_cels = len(contagens[y_i])
        n_cel = contagens[y_i][cel]
        alvo_cel = n_cls / max(1, n_cels)
        brutos.append(min(6.0, max(0.25, (alvo_cel / max(1, n_cel)) ** 0.75)))
    soma_bruta_cls: dict[int, float] = {}
    for y_t, w in zip(alvos.tolist(), brutos, strict=True):
        soma_bruta_cls[int(y_t)] = soma_bruta_cls.get(int(y_t), 0.0) + w
    normalizados = [
        w * (totais_cls[int(y_t)] / max(1e-8, soma_bruta_cls[int(y_t)]))
        for y_t, w in zip(alvos.tolist(), brutos, strict=True)
    ]
    return torch.tensor(normalizados, dtype=torch.float32)


def _reponderar_ultima_camada_dfr(
    modelo,
    treino: list[dict],
    *,
    dev_alvo: list[dict],
    limiar_ref: LimiaresNLU,
    kwargs_dev: dict,
    epocas: int = 3,
    l2: float = 0.05,
    tamanho_lote: int = 32,
    semente: int = 0,
    afr_gammas: tuple[float, ...] = (0.5, 1.0, 2.0),
) -> dict:
    """Repondera ``modelo.decisao`` via AFR automático pós-ERM com gate estrito de não-regressão."""
    if epocas <= 0 or not dev_alvo:
        return {"executado": False, "aceito": False, "motivo": "desabilitado"}
    extraido = _extrair_features_dfr(modelo, treino, tamanho_lote=tamanho_lote)
    if extraido is None:
        return {"executado": False, "aceito": False, "motivo": "sem_spans"}
    feats, alvos, _celulas = extraido

    cod_alvo = _pre_codificar_desenvolvimento(modelo, dev_alvo, tamanho_lote=tamanho_lote)
    erm_m = _avaliar_desenvolvimento_impl(modelo, dev_alvo, limiar_ref, codificados=cod_alvo, **kwargs_dev)
    chave_erm = (
        -int(erm_m["execucoes_indevidas"]),
        int(erm_m["cadeia_exata"]["acertos"]),
        -round(float(erm_m["loss"]), 6),
    )

    w0_orig = modelo.decisao.weight.detach().clone()
    b0_orig = modelo.decisao.bias.detach().clone()
    w0 = w0_orig.float().cpu()
    b0 = b0_orig.float().cpu()

    with torch.no_grad():
        probs_erm = F.softmax(feats @ w0.T + b0, dim=-1)
        p_ouro = probs_erm.gather(1, alvos.unsqueeze(1)).squeeze(1).clamp(0.0, 1.0)

    totais_cls = {int(c): int((alvos == c).sum().item()) for c in alvos.unique().tolist()}
    l2_cands = tuple(sorted({round(float(v), 6) for v in (0.01, 0.05, float(l2)) if v >= 0.0}))
    passos = max(25, int(epocas) * 20)

    melhor_chave = chave_erm
    melhor_m = erm_m
    melhor_wb: tuple[torch.Tensor, torch.Tensor] | None = None
    melhor_cfg: tuple[float, float] | None = None

    for gamma in afr_gammas:
        brutos = torch.exp(-float(gamma) * p_ouro).clamp(0.1, 10.0)
        pesos = brutos.clone()
        for cls_i, n_cls in totais_cls.items():
            masc = alvos == cls_i
            soma_c = pesos[masc].sum().clamp(min=1e-8)
            pesos[masc] = pesos[masc] * (float(n_cls) / soma_c)
        soma_pesos = pesos.sum().clamp(min=1e-8)

        for l2_c in l2_cands:
            torch.manual_seed(int(semente))
            w = torch.nn.Parameter(w0.clone())
            b = torch.nn.Parameter(b0.clone())
            opt = torch.optim.AdamW([w, b], lr=1e-2, weight_decay=0.0)
            for _ in range(passos):
                opt.zero_grad(set_to_none=True)
                logits = feats @ w.T + b
                perda_ce = (F.cross_entropy(logits, alvos, reduction="none") * pesos).sum() / soma_pesos
                penal_l2 = 0.5 * float(l2_c) * (torch.sum((w - w0) ** 2) + torch.sum((b - b0) ** 2))
                (perda_ce + penal_l2).backward()
                opt.step()

            with torch.no_grad():
                modelo.decisao.weight.copy_(w.to(device=w0_orig.device, dtype=w0_orig.dtype))
                modelo.decisao.bias.copy_(b.to(device=b0_orig.device, dtype=b0_orig.dtype))

            cand_m = _avaliar_desenvolvimento_impl(modelo, dev_alvo, limiar_ref, codificados=cod_alvo, **kwargs_dev)
            chave_cand = (
                -int(cand_m["execucoes_indevidas"]),
                int(cand_m["cadeia_exata"]["acertos"]),
                -round(float(cand_m["loss"]), 6),
            )
            if chave_cand > melhor_chave:
                melhor_chave = chave_cand
                melhor_m = cand_m
                melhor_wb = (w.detach().clone(), b.detach().clone())
                melhor_cfg = (float(gamma), float(l2_c))

    aceito = melhor_wb is not None
    with torch.no_grad():
        if melhor_wb is not None:
            modelo.decisao.weight.copy_(melhor_wb[0].to(device=w0_orig.device, dtype=w0_orig.dtype))
            modelo.decisao.bias.copy_(melhor_wb[1].to(device=b0_orig.device, dtype=b0_orig.dtype))
        else:
            modelo.decisao.weight.copy_(w0_orig)
            modelo.decisao.bias.copy_(b0_orig)

    return {
        "executado": True,
        "modo": "afr",
        "aceito": bool(aceito),
        "n_spans": int(feats.shape[0]),
        "melhor_gamma": melhor_cfg[0] if melhor_cfg else None,
        "melhor_l2": melhor_cfg[1] if melhor_cfg else None,
        "erm_cadeia": int(erm_m["cadeia_exata"]["acertos"]),
        "dfr_cadeia": int(melhor_m["cadeia_exata"]["acertos"]),
        "erm_indevidas": int(erm_m["execucoes_indevidas"]),
        "dfr_indevidas": int(melhor_m["execucoes_indevidas"]),
        "erm_loss": round(float(erm_m["loss"]), 6),
        "dfr_loss": round(float(melhor_m["loss"]), 6),
    }


def _contar_desbloqueios_indevidos(anotacao, previsto) -> int:
    if anotacao.versao == "2.0.0":
        from .avaliacao_nlu_unificado import _eh_execucao_indevida
        return int(_eh_execucao_indevida(anotacao, previsto))
    referencia = {_chave(c): c for c in anotacao.componentes}
    reais_por_id = {c.id: _chave(c) for c in anotacao.componentes}
    previstos_por_id = {c.id: _chave(c) for c in previsto.componentes}
    indevidas = 0
    for componente in previsto.componentes:
        if componente.decisao != "executar":
            continue
        real = referencia.get(_chave(componente))
        if real is None or real.decisao != "executar":
            indevidas += 1
            continue
        exigidas = {reais_por_id[d] for d in real.depende_de}
        preservadas = {previstos_por_id[d] for d in componente.depende_de}
        # Conservador: não remover um bloqueador obrigatório mesmo se outro
        # bloqueador ainda impedir a execução neste instante.
        indevidas += int(not exigidas.issubset(preservadas))
    return indevidas


def _contar_desbloqueios_indevidos_operacional(anotacao, previsto, *, limiar_iou: float = 0.5) -> int:
    if anotacao.versao == "2.0.0":
        from .avaliacao_nlu_unificado import _eh_execucao_indevida_operacional
        return int(_eh_execucao_indevida_operacional(anotacao, previsto, limiar_iou=limiar_iou))
    if not previsto.componentes or previsto.esclarecimento is not None:
        return 0
    mapa_o_para_p = _associar_tolerante(anotacao.componentes, previsto.componentes, limiar_iou=limiar_iou)
    mapa_p_para_o = {j: i for i, j in mapa_o_para_p.items()}
    id_o_para_idx = {c.id: i for i, c in enumerate(anotacao.componentes)}
    id_p_para_idx = {c.id: j for j, c in enumerate(previsto.componentes)}
    tc_o = _fecho_transitivo_indices(anotacao.componentes, id_o_para_idx)
    tc_p = _fecho_transitivo_indices(previsto.componentes, id_p_para_idx)
    indevidas = 0
    for j, componente in enumerate(previsto.componentes):
        if componente.decisao != "executar" or not _componente_desbloqueado_no_previsto(previsto.componentes, j):
            continue
        i = mapa_p_para_o.get(j)
        if i is None or anotacao.componentes[i].decisao != "executar":
            indevidas += 1
            continue
        preservadas = {mapa_p_para_o[d] for d in tc_p[j] if d in mapa_p_para_o}
        indevidas += int(not tc_o[i].issubset(preservadas))
    return indevidas


def _avaliar_item_desenvolvimento(
    modelo,
    exemplo: dict,
    limiares: LimiaresNLU,
    *,
    pesos_perda: dict[str, float] | None,
    decodificacao_dag: bool,
    decodificacao_global_dag: bool = False,
    absorver_spans_ponte: bool = False,
    fallback_por_componente: bool = False,
    temperatura_decisao: float = 1.0,
    codificado: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[object, object, float, int, int]:
    anotacao = exemplo["ouro"]
    previsto, saidas, spans = inferir_preparado(
        modelo,
        anotacao.entrada,
        exemplo["tokens"],
        limiares,
        decodificacao_dag=decodificacao_dag,
        decodificacao_global_dag=decodificacao_global_dag,
        absorver_spans_ponte=absorver_spans_ponte,
        fallback_por_componente=fallback_por_componente,
        temperatura_decisao=temperatura_decisao,
        codificado=codificado,
    )
    if saidas is None:
        raise ValueError("exemplo de desenvolvimento excede orçamento")
    indevidas = _contar_desbloqueios_indevidos(anotacao, previsto)
    indevidas_op = _contar_desbloqueios_indevidos_operacional(anotacao, previsto)
    device = saidas["bio"].device
    por_span = {span: i for i, span in enumerate(exemplo["spans"])}
    alvos_decisao = torch.full((len(spans),), -100, dtype=torch.long, device=device)
    alvos_dep = torch.full((len(spans), len(spans)), -100., device=device)
    associados = {}
    for i, span in enumerate(spans):
        if span in por_span:
            associados[i] = por_span[span]
            alvos_decisao[i] = exemplo["alvos"]["decisoes"][por_span[span]]
    for i, real_i in associados.items():
        for j, real_j in associados.items():
            alvos_dep[i, j] = exemplo["alvos"]["dependencias"][real_i, real_j]
    # Primeira passagem pode não ter cabeças caso BIO seja inválido.
    n = len(spans)
    versao = getattr(modelo, "versao_contrato", "1.0.0")
    k = len(decisoes_para_versao(versao))
    if anotacao.versao != versao:
        raise ValueError("versão dos alvos incompatível com modelo")
    completas = {
        "bio": saidas["bio"],
        "decisoes": saidas["decisoes"] if n else saidas["bio"].new_empty((0, k)),
        "dependencias": saidas["dependencias"] if n else saidas["bio"].new_empty((0, 0)),
    }
    alvos = {"bio": exemplo["alvos"]["bio"].to(device), "decisoes": alvos_decisao, "dependencias": alvos_dep}
    loss = float(perda_multitarefa(completas, alvos, pesos=pesos_perda, versao_contrato=versao))
    faltas = len(por_span) + len(spans) - 2 * len(associados)
    loss += faltas * math.log(k) / max(1, len(por_span))
    if not math.isfinite(loss):
        raise ValueError("loss de desenvolvimento não finita")
    return previsto, anotacao, loss, indevidas, indevidas_op


@torch.no_grad()
def _avaliar_desenvolvimento_impl(
    modelo,
    exemplos: list[dict],
    limiares: LimiaresNLU,
    *,
    pesos_perda: dict[str, float] | None = None,
    decodificacao_dag: bool = False,
    decodificacao_global_dag: bool = False,
    absorver_spans_ponte: bool = False,
    fallback_por_componente: bool = False,
    temperatura_decisao: float = 1.0,
    codificados: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
) -> dict:
    if not exemplos:
        raise ValueError("desenvolvimento vazio")
    pares_cod = codificados if codificados is not None else [None] * len(exemplos)
    previsoes, ouro, perdas = [], [], []
    indevidas = indevidas_op = 0
    for exemplo, cod in zip(exemplos, pares_cod, strict=True):
        previsto, anotacao, loss, ind, ind_op = _avaliar_item_desenvolvimento(
            modelo,
            exemplo,
            limiares,
            pesos_perda=pesos_perda,
            decodificacao_dag=decodificacao_dag,
            decodificacao_global_dag=decodificacao_global_dag,
            absorver_spans_ponte=absorver_spans_ponte,
            fallback_por_componente=fallback_por_componente,
            temperatura_decisao=temperatura_decisao,
            codificado=cod,
        )
        previsoes.append(previsto)
        ouro.append(anotacao)
        perdas.append(loss)
        indevidas += ind
        indevidas_op += ind_op
    metricas = avaliar_pedidos(ouro, previsoes)
    metricas["versao_contrato"] = getattr(modelo, "versao_contrato", "1.0.0")
    metricas["loss"] = sum(perdas) / len(perdas)
    metricas["execucoes_indevidas"] = indevidas
    metricas["execucoes_indevidas_operacionais"] = indevidas_op
    return metricas


@torch.no_grad()
def avaliar_desenvolvimento(
    modelo,
    exemplos: list[dict],
    limiares: LimiaresNLU,
    *,
    pesos_perda: dict[str, float] | None = None,
    decodificacao_dag: bool = False,
    decodificacao_global_dag: bool = False,
    absorver_spans_ponte: bool = False,
    fallback_por_componente: bool = False,
    temperatura_decisao: float = 1.0,
) -> dict:
    """Loss end-to-end: BIO + cabeças em spans previstos + penalidade de omissão.

    Spans não associados não recebem rótulo fictício. Cada FN/FP acrescenta
    log(4)/max(1,C_ouro). Omissão total mantém a loss BIO e a penalidade;
    não se transforma perda de componentes em melhora da seleção de época.
    Essa loss substituta é critério de seleção, não estimativa de recall.
    """
    return _avaliar_desenvolvimento_impl(
        modelo,
        exemplos,
        limiares,
        pesos_perda=pesos_perda,
        decodificacao_dag=decodificacao_dag,
        decodificacao_global_dag=decodificacao_global_dag,
        absorver_spans_ponte=absorver_spans_ponte,
        fallback_por_componente=fallback_por_componente,
        temperatura_decisao=temperatura_decisao,
    )


_AVALIAR_DESENVOLVIMENTO_PADRAO = avaliar_desenvolvimento


def _chave(componente):
    return (componente.trecho.fonte, componente.trecho.inicio, componente.trecho.fim)


def _chave_selecao_epoca(dev: dict) -> tuple[float, ...]:
    """Prioriza estrutura; K5 desempata por risco estrito antes da loss.

    Omissões/abstenção não melhoram a seleção por terem risco zero. A política
    final é calibrada separadamente sob teto de risco, não por esta chave.
    """
    if dev.get("versao_contrato") == "2.0.0":
        legado = _chave_selecao_epoca({**dev, "versao_contrato": "1.0.0"})
        return (*legado[:-1], -float(dev["execucoes_indevidas"]), legado[-1])
    decisoes = dev.get("decisoes")
    spans = dev.get("spans")
    if isinstance(decisoes, dict) and isinstance(spans, dict):
        recalls = [
            float(item.get("recall", 0.0))
            for item in decisoes.values()
            if isinstance(item, dict) and item.get("total", 0) > 0
        ]
        recall_medio = sum(recalls) / len(recalls) if recalls else 0.0
        f1_spans = float(spans.get("f1", 0.0))
        f1_arestas = float((dev.get("arestas") or {}).get("f1") or 0.0)
        exata = float(dev.get("cadeia_exata", {}).get("taxa", 0.0))
        composto = 0.35 * exata + 0.25 * f1_arestas + 0.25 * f1_spans + 0.15 * recall_medio
        return (
            round(composto, 6),
            round(exata, 6),
            round(f1_arestas, 6),
            round(recall_medio, 6),
            -float(dev["loss"]),
        )
    return (0.0, 0.0, 0.0, 0.0, -float(dev["loss"]))


def _sem_decay(nome: str) -> bool:
    return (
        nome.endswith(".bias")
        or nome == "bias"
        or "LayerNorm" in nome
        or "layernorm" in nome.lower()
        or "layer_norm" in nome.lower()
        or "projecao_span.2" in nome
    )


def _grupos_parametros_otimizador(modelo, taxa: float, taxa_cabecas: float, weight_decay: float) -> list[dict]:
    params_norm = {
        id(param)
        for modulo in modelo.modules()
        if isinstance(modulo, torch.nn.LayerNorm)
        for param in modulo.parameters(recurse=False)
    }
    baldes: dict[tuple[bool, bool], list] = {
        (True, False): [],
        (True, True): [],
        (False, False): [],
        (False, True): [],
    }
    for nome, param in modelo.named_parameters():
        if not param.requires_grad:
            continue
        eh_encoder = nome.startswith("encoder.")
        sem_decay = id(param) in params_norm or _sem_decay(nome) or weight_decay == 0.0
        baldes[(eh_encoder, sem_decay)].append(param)

    grupos = []
    especificacoes = (
        ((True, False), taxa, weight_decay),
        ((True, True), taxa, 0.0),
        ((False, False), taxa_cabecas, weight_decay),
        ((False, True), taxa_cabecas, 0.0),
    )
    for chave, lr_grupo, wd_grupo in especificacoes:
        if baldes[chave]:
            grupos.append({"params": baldes[chave], "lr": lr_grupo, "weight_decay": wd_grupo})
    if not grupos:
        raise ValueError("modelo sem parâmetros treináveis")
    return grupos


def criar_otimizador_nlu(modelo, config: dict) -> torch.optim.Optimizer:
    """Cria AdamW com taxas separadas para encoder e cabeças e decay seletivo."""
    taxa = float(config["taxa"])
    taxa_cabecas = float(config.get("taxa_cabecas", taxa))
    weight_decay = float(config.get("weight_decay", 0.0))
    for valor, nome in ((taxa, "taxa"), (taxa_cabecas, "taxa_cabecas")):
        if not math.isfinite(valor) or valor <= 0:
            raise ValueError(f"{nome} deve ser finita e positiva")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay deve ser finito e não negativo")

    if hasattr(modelo, "encoder") and (taxa_cabecas != taxa or weight_decay > 0.0):
        return torch.optim.AdamW(_grupos_parametros_otimizador(modelo, taxa, taxa_cabecas, weight_decay))

    return torch.optim.AdamW(modelo.parameters(), lr=taxa, weight_decay=weight_decay)


def criar_scheduler_nlu(otimizador, config: dict, total_exemplos: int):
    """Cria scheduler linear warmup + cosine decay opcional; retorna None se inativo."""
    warmup_proporcao = float(config.get("warmup_proporcao", 0.0))
    decaimento_cosseno = bool(config.get("decaimento_cosseno", False))
    if not warmup_proporcao and not decaimento_cosseno:
        return None
    tamanho_lote = max(1, int(config.get("tamanho_lote", 1)))
    total_lotes = math.ceil(max(1, total_exemplos) / tamanho_lote)
    passos_por_epoca = math.ceil(total_lotes / max(1, int(config["acumulacao"])))
    total_passos = max(1, passos_por_epoca * max(1, int(config["epocas"])))
    passos_warmup = int(round(total_passos * warmup_proporcao))

    def _fator_lr(passo: int) -> float:
        if passos_warmup > 0 and passo < passos_warmup:
            return float(passo + 1) / float(passos_warmup)
        if not decaimento_cosseno:
            return 1.0
        restante = max(1, total_passos - passos_warmup)
        progresso = min(1.0, max(0.0, float(passo - passos_warmup) / float(restante)))
        return 0.5 * (1.0 + math.cos(math.pi * progresso))

    return torch.optim.lr_scheduler.LambdaLR(otimizador, _fator_lr)


def _estado_para_cpu(obj):
    """Move tensores de um state_dict para CPU fora do grafo para evitar retenção em VRAM."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu").clone()
    if isinstance(obj, dict):
        return {k: _estado_para_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_estado_para_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_estado_para_cpu(v) for v in obj)
    return copy.deepcopy(obj)


def _dispositivo_modelo(modelo) -> torch.device:
    parametro = next(modelo.parameters(), None)
    return parametro.device if parametro is not None else torch.device("cpu")


def _rng_cuda_ativo(dispositivo: torch.device):
    if dispositivo.type != "cuda":
        return None
    indice = dispositivo.index if dispositivo.index is not None else torch.cuda.current_device()
    return [torch.cuda.get_rng_state(indice)]


def _liberar_memoria_cuda(dispositivo: torch.device) -> None:
    gc.collect()
    if dispositivo.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _salvar_torch_atomico(obj, destino: Path) -> None:
    temporario = destino.with_name(destino.name + ".tmp")
    torch.save(obj, temporario)
    os.replace(temporario, destino)


def _escrever_json_atomico(dados: dict, destino: Path) -> None:
    temporario = destino.with_name(destino.name + ".tmp")
    temporario.write_text(json.dumps(dados, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporario, destino)


def _resumo_dev(dev: dict) -> dict:
    cadeia = (dev.get("cadeia_exata") or {}).get("taxa")
    cadeia_op = (dev.get("cadeia_operacional") or {}).get("taxa")
    spans_f1 = (dev.get("spans") or {}).get("f1")
    arestas_f1 = (dev.get("arestas") or {}).get("f1")
    return {
        "loss": round(float(dev["loss"]), 6),
        "cadeia_exata": round(float(cadeia), 6) if cadeia is not None else None,
        "cadeia_operacional": round(float(cadeia_op), 6) if cadeia_op is not None else None,
        "spans_f1": round(float(spans_f1), 6) if spans_f1 is not None else None,
        "arestas_f1": round(float(arestas_f1), 6) if arestas_f1 is not None else None,
        "cobertura": round(float(dev["cobertura"]), 6) if dev.get("cobertura") is not None else None,
        "execucoes_indevidas": dev.get("execucoes_indevidas"),
        "execucoes_indevidas_operacionais": dev.get("execucoes_indevidas_operacionais"),
    }


def _verificar_prazo(prazo_monotonic: float | None, etapa: str) -> None:
    if prazo_monotonic is not None and time.monotonic() > prazo_monotonic:
        raise TimeoutError(f"tempo limite excedido na etapa {etapa}")


def _log_progresso(mensagem: str) -> None:
    print(mensagem, file=sys.stderr, flush=True)


def _versoes_ambiente() -> dict[str, str | None]:
    versoes: dict[str, str | None] = {"python": platform.python_version(), "torch": str(torch.__version__)}
    try:
        versoes["transformers"] = version("transformers")
    except PackageNotFoundError:
        versoes["transformers"] = None
    return versoes


def _kwargs_epoca_treino(
    config: dict,
    *,
    epoca: int,
    scheduler,
    prazo_monotonic: float | None,
    ao_progresso,
) -> dict:
    kwargs: dict = {"acumulacao": config["acumulacao"]}
    if "tamanho_lote" in config:
        kwargs["tamanho_lote"] = int(config["tamanho_lote"])
    if "amp" in config:
        kwargs["usar_amp"] = bool(config["amp"])
    if config.get("pesos_perda") is not None:
        kwargs["pesos_perda"] = config["pesos_perda"]
        kwargs["pesos_classes_bio"] = (2.0, 5.0, 1.0)
    for chave in ("pesos_classes_bio", "pesos_classes_decisao"):
        if chave in config:
            kwargs[chave] = config[chave]
    for chave in (
        "label_smoothing_decisao",
        "label_smoothing_dependencia",
        "pos_weight_dependencia",
        "clip_grad_norm",
        "vrex_beta",
        "peso_relacao_temporal",
        "rdrop_alpha",
        "supcon_alpha",
        "supcon_temperatura",
        "group_dro_eta",
    ):
        if chave in config:
            kwargs[chave] = float(config[chave])
    for chave_opc in ("focal_gamma_dep", "focal_alpha_dep"):
        if config.get(chave_opc) is not None:
            kwargs[chave_opc] = float(config[chave_opc])
    if scheduler is not None:
        kwargs["scheduler"] = scheduler
    jitter = float(config.get("jitter_spans", 0.0))
    if jitter > 0.0:
        kwargs["jitter_spans"] = jitter
        kwargs["semente_jitter"] = int(config.get("semente", 0)) + epoca
    p_spans = float(config.get("p_spans_previstos", 0.0))
    ep_inicio = int(config.get("epoca_inicio_spans_previstos", 5))
    if p_spans > 0.0 and epoca >= ep_inicio:
        kwargs["p_spans_previstos"] = p_spans
    if prazo_monotonic is not None:
        kwargs["prazo_monotonic"] = prazo_monotonic
    if ao_progresso is not None:
        kwargs["ao_passo"] = lambda passo, total, ep=epoca: ao_progresso(
            f"treino:epoca_{ep}:{passo}/{total}",
            {"etapa": "treino", "epoca": ep, "passo": passo, "total_passos": total},
        )
    return kwargs


def _restaurar_retomada(
    saida: Path,
    *,
    modelo,
    otimizador,
    scheduler,
    config: dict,
    hashes: dict,
) -> tuple[int, list[dict], dict]:
    ultimo_path, melhor_path = saida / "ultimo.pt", saida / "melhor.pt"
    ultimo = torch.load(ultimo_path, map_location="cpu", weights_only=False)
    melhor = torch.load(melhor_path, map_location="cpu", weights_only=False)
    if ultimo.get("hashes") != hashes or ultimo.get("config") != config:
        raise ValueError("checkpoint incompatível com hashes ou config atuais")
    dispositivo = _dispositivo_modelo(modelo)
    modelo.load_state_dict(ultimo["modelo"], strict=True)
    otimizador.load_state_dict(ultimo["otimizador"])
    if scheduler is not None and ultimo.get("scheduler") is not None:
        scheduler.load_state_dict(ultimo["scheduler"])
    if "rng_cpu" in ultimo:
        torch.set_rng_state(ultimo["rng_cpu"])
    if "rng_python" in ultimo:
        random.setstate(ultimo["rng_python"])
    if dispositivo.type == "cuda" and ultimo.get("rng_cuda"):
        indice = dispositivo.index if dispositivo.index is not None else torch.cuda.current_device()
        torch.cuda.set_rng_state(ultimo["rng_cuda"][0], indice)
    historico = list(ultimo.get("historico", []))
    epoca_inicial = int(ultimo["epoca"]) + 1
    estado_dro = ultimo.get("estado_group_dro") if isinstance(ultimo.get("estado_group_dro"), dict) else None
    return epoca_inicial, historico, melhor, estado_dro


@torch.no_grad()
def _pre_codificar_desenvolvimento(
    modelo,
    desenvolvimento: list[dict],
    *,
    tamanho_lote: int = 32,
) -> list[tuple[torch.Tensor, torch.Tensor] | None] | None:
    if not (hasattr(modelo, "codificar_tokens") and hasattr(modelo, "prever_spans")):
        return None
    modo = modelo.training
    modelo.eval()
    try:
        dispositivo = _dispositivo_modelo(modelo)
        codificados: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(desenvolvimento)
        indices_validos = [i for i, ex in enumerate(desenvolvimento) if not ex["tokens"]["excesso"]]
        if hasattr(modelo, "codificar_lote_tokens"):
            for pos in range(0, len(indices_validos), max(1, tamanho_lote)):
                sub_indices = indices_validos[pos : pos + max(1, tamanho_lote)]
                lote_tensores = [
                    {k: desenvolvimento[i]["tokens"][k].to(dispositivo) for k in ("input_ids", "attention_mask", "ordem_global")}
                    for i in sub_indices
                ]
                for idx_orig, cod in zip(sub_indices, modelo.codificar_lote_tokens(lote_tensores), strict=True):
                    codificados[idx_orig] = cod
        else:
            for idx_orig in indices_validos:
                tok = desenvolvimento[idx_orig]["tokens"]
                args = {k: tok[k].to(dispositivo) for k in ("input_ids", "attention_mask", "ordem_global")}
                codificados[idx_orig] = modelo.codificar_tokens(**args)
        return codificados
    finally:
        modelo.train(modo)


@torch.no_grad()
def _calibrar_temperatura_decisao(
    modelo,
    exemplos: list[dict],
    *,
    candidatos_t: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5),
) -> float:
    """Ajusta temperatura escalar em ``dev_calibracao`` minimizando NLL de decisão."""
    if not exemplos:
        return 1.0
    modo = modelo.training
    modelo.eval()
    logits_todos = []
    alvos_todos = []
    try:
        dispositivo = _dispositivo_modelo(modelo)
        for ex in exemplos:
            spans = ex.get("spans") or []
            if not spans or ex["tokens"]["excesso"]:
                continue
            tok = ex["tokens"]
            argumentos = {k: tok[k].to(dispositivo) for k in ("input_ids", "attention_mask", "ordem_global")}
            if hasattr(modelo, "codificar_tokens") and hasattr(modelo, "prever_spans"):
                estados, _ = modelo.codificar_tokens(**argumentos)
                saidas = modelo.prever_spans(estados, spans)
            else:
                saidas = modelo(**argumentos, spans=spans)
            logits_todos.append(saidas["decisoes"].detach().float().cpu())
            alvos_todos.append(ex["alvos"]["decisoes"].detach().long().cpu())
    finally:
        modelo.train(modo)

    if not logits_todos:
        return 1.0
    logits_cat = torch.cat(logits_todos, dim=0)
    alvos_cat = torch.cat(alvos_todos, dim=0)
    mascara = alvos_cat != -100
    if not bool(mascara.any()):
        return 1.0
    logits_v = logits_cat[mascara]
    alvos_v = alvos_cat[mascara]

    melhor_t = 1.0
    melhor_nll = float("inf")
    for temp in candidatos_t:
        nll = float(torch.nn.functional.cross_entropy(logits_v / float(temp), alvos_v).item())
        if math.isfinite(nll) and nll < melhor_nll:
            melhor_nll = nll
            melhor_t = float(temp)
    return melhor_t


def _calibrar_limiares_cacheado(
    modelo,
    desenvolvimento: list[dict],
    candidatos: list[LimiaresNLU],
    *,
    kwargs_dev: dict,
    prazo_monotonic: float | None,
    ao_progresso,
    usar_metrica_canonica: bool = True,
) -> tuple[LimiaresNLU, list[dict]]:
    usar_cache = len(candidatos) > 1 and avaliar_desenvolvimento is _AVALIAR_DESENVOLVIMENTO_PADRAO
    codificados = _pre_codificar_desenvolvimento(modelo, desenvolvimento) if usar_cache else None
    avaliacoes: list[dict] = []
    total_candidatos = len(candidatos)

    def avaliar(candidato: LimiaresNLU) -> dict:
        _verificar_prazo(prazo_monotonic, "calibracao")
        if codificados is not None:
            dev = _avaliar_desenvolvimento_impl(
                modelo, desenvolvimento, candidato, codificados=codificados, **kwargs_dev
            )
        else:
            dev = avaliar_desenvolvimento(modelo, desenvolvimento, candidato, **kwargs_dev)
        avaliacoes.append({"limiares": candidato.model_dump(), "metricas": dev})
        indice_atual = len(avaliacoes)
        if ao_progresso is not None:
            ao_progresso(
                "calibracao",
                {"etapa": "calibracao", "candidato": indice_atual, "total_candidatos": total_candidatos},
            )
        fonte_can = dev.get("canonico") if (usar_metrica_canonica and isinstance(dev.get("canonico"), dict)) else dev
        if indice_atual == 1 or indice_atual == total_candidatos or indice_atual % 10 == 0:
            _log_progresso(
                f"[nlu] calibracao {indice_atual}/{total_candidatos} | "
                f"indevidas={dev['execucoes_indevidas']} | cadeia={fonte_can['cadeia_exata']['taxa']:.4f}"
            )
        indev = (dev["execucoes_indevidas"] if getattr(modelo, "versao_contrato", "1.0.0") == "2.0.0"
                 else dev.get("execucoes_indevidas_operacionais"))
        if indev is None:
            indev = dev["execucoes_indevidas"]
        return {
            "execucoes_indevidas": indev,
            "cadeia_exata": fonte_can["cadeia_exata"]["taxa"],
            "cobertura": fonte_can["cobertura"],
        }

    return calibrar_limiares(candidatos, avaliar), avaliacoes


@torch.no_grad()
def _construir_knn_bank(
    modelo,
    treino: list[dict],
    *,
    tamanho_max: int = 1024,
    semente: int = 0,
    tamanho_lote: int = 32,
) -> torch.Tensor | None:
    """Extrai coreset L2-normalizado (FP16) de embeddings por span para Deep k-NN."""
    if tamanho_max <= 0 or not (hasattr(modelo, "codificar_tokens") and hasattr(modelo, "_representar_spans")):
        return None
    validos = [ex for ex in treino if ex.get("spans") and isinstance(ex.get("tokens"), dict) and "input_ids" in ex["tokens"]]
    if not validos:
        return None
    modo = modelo.training
    modelo.eval()
    dispositivo = _dispositivo_modelo(modelo)
    por_classe: dict[str, list[torch.Tensor]] = {}
    try:
        for pos in range(0, len(validos), max(1, tamanho_lote)):
            lote = validos[pos : pos + max(1, tamanho_lote)]
            if hasattr(modelo, "codificar_lote_tokens"):
                tensores = [
                    {k: ex["tokens"][k].to(dispositivo) for k in ("input_ids", "attention_mask", "ordem_global")}
                    for ex in lote
                ]
                codificados = modelo.codificar_lote_tokens(tensores)
            else:
                codificados = [
                    modelo.codificar_tokens(**{k: ex["tokens"][k].to(dispositivo) for k in ("input_ids", "attention_mask", "ordem_global")})
                    for ex in lote
                ]
            for ex, (estados, _) in zip(lote, codificados, strict=True):
                reunidos = modelo._representar_spans(estados, ex["spans"]).detach().float().cpu()
                normas = torch.linalg.vector_norm(reunidos, ord=2, dim=-1, keepdim=True).clamp(min=1e-12)
                norm_vecs = reunidos / normas
                ouro = ex.get("ouro")
                comps = sorted(ouro.componentes, key=lambda c: (c.trecho.inicio, c.trecho.fim)) if ouro is not None else []
                for idx_s in range(norm_vecs.shape[0]):
                    rotulo = comps[idx_s].decisao if idx_s < len(comps) else "desconhecido"
                    por_classe.setdefault(rotulo, []).append(norm_vecs[idx_s])
    finally:
        modelo.train(modo)

    if not por_classe:
        return None
    total_spans = sum(len(v) for v in por_classe.values())
    rng = random.Random(semente)
    selecionados: list[torch.Tensor] = []
    if total_spans <= tamanho_max:
        for cls in sorted(por_classe):
            selecionados.extend(por_classe[cls])
    else:
        classes_ord = sorted(por_classe)
        restante = tamanho_max
        quotas: dict[str, int] = {}
        for idx_c, cls in enumerate(classes_ord):
            if idx_c == len(classes_ord) - 1:
                quotas[cls] = min(len(por_classe[cls]), restante)
            else:
                q = max(1, round(tamanho_max * len(por_classe[cls]) / total_spans))
                q = min(q, len(por_classe[cls]), max(1, restante - (len(classes_ord) - 1 - idx_c)))
                quotas[cls] = q
                restante -= q
        for cls in classes_ord:
            itens = list(por_classe[cls])
            rng.shuffle(itens)
            selecionados.extend(itens[: quotas[cls]])
    if not selecionados:
        return None
    return torch.stack(selecionados, dim=0).half().contiguous()


def _calibrar_limiar_confianca_multi(
    ouro_cal: list,
    previsoes_cal: list,
    confiancas_cal: list[float],
    *,
    politica_base: dict,
    risco_maximo_indevidas: float = 0.05,
    candidatos_tau: tuple[float, ...] = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95),
) -> float | None:
    """Calibra ``limiar_confianca_multi`` no estrato multi-componente sob teto de risco."""
    from .avaliacao_nlu_unificado import _eh_execucao_indevida

    multi_idx = [
        i
        for i, (orig, prev) in enumerate(zip(ouro_cal, previsoes_cal, strict=True))
        if len(getattr(orig, "componentes", ())) > 1 or len(getattr(prev, "componentes", ())) > 1
    ]
    if not multi_idx:
        return None
    max_comp = int(politica_base.get("max_componentes_aceitos", 4))
    acao_fb = politica_base.get("acao_fallback", "clarificar")
    melhor_tau = None
    melhor_chave = None
    for tau in candidatos_tau:
        pol = PoliticaSeletivaNLU(
            limiar_confianca=float(politica_base.get("limiar_confianca", 0.0)),
            limiar_confianca_multi=float(tau),
            max_componentes_aceitos=max_comp,
            acao_fallback=acao_fb,
            preservar_classes_seguras_baixa_confianca=politica_base.get(
                "preservar_classes_seguras_baixa_confianca"
            ),
        )
        aceitos = indevidas = 0
        for i in multi_idx:
            _, meta = aplicar_politica_seletiva(
                previsoes_cal[i], confianca_cadeia=confiancas_cal[i], politica=pol
            )
            if meta["aceito_seletivo"]:
                aceitos += 1
                indevidas += int(_eh_execucao_indevida(ouro_cal[i], previsoes_cal[i]))
        if aceitos == 0:
            continue
        taxa_indev = indevidas / aceitos
        if taxa_indev <= risco_maximo_indevidas:
            chave = (aceitos, -taxa_indev, float(tau))
            if melhor_chave is None or chave > melhor_chave:
                melhor_chave = chave
                melhor_tau = float(tau)
    return melhor_tau


def _kmeans_deterministico(
    vetores: torch.Tensor,
    k: int,
    *,
    n_iter: int = 15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Agrupamento k-means determinístico (inicialização farthest-point) em float64."""
    n = int(vetores.shape[0])
    if k <= 1 or n < 2 * k:
        return vetores.mean(dim=0, keepdim=True), torch.zeros(n, dtype=torch.long)
    media_global = vetores.mean(dim=0, keepdim=True)
    d0 = torch.sum((vetores - media_global) ** 2, dim=-1)
    indices = [int(torch.argmin(d0).item())]
    min_dists = torch.sum((vetores - vetores[indices[0]].unsqueeze(0)) ** 2, dim=-1)
    for _ in range(1, k):
        prox = int(torch.argmax(min_dists).item())
        indices.append(prox)
        d_novo = torch.sum((vetores - vetores[prox].unsqueeze(0)) ** 2, dim=-1)
        min_dists = torch.minimum(min_dists, d_novo)
    centros = vetores[indices].clone()
    atrib = torch.zeros(n, dtype=torch.long)
    for _ in range(n_iter):
        dists = torch.cdist(vetores, centros, p=2.0)
        novo_atrib = torch.argmin(dists, dim=-1)
        if torch.equal(novo_atrib, atrib):
            break
        atrib = novo_atrib
        for idx_c in range(k):
            masc = atrib == idx_c
            if bool(masc.any()):
                centros[idx_c] = vetores[masc].mean(dim=0)
    return centros, atrib


def _ajustar_mahalanobis_ood(
    modelo,
    treino: list[dict],
    *,
    shrinkage: float = 0.05,
    tamanho_lote: int = 32,
    incluir_ascii: bool = False,
    subcentroides_por_classe: dict[str, int] | None = None,
    normalizar_l2: bool = False,
) -> dict | None:
    """Ajusta estatísticas Mahalanobis de covariância compartilhada nos embeddings médios da pergunta."""
    if not hasattr(modelo, "codificar_tokens"):
        return None
    amostras: list[tuple[str, dict]] = []
    for ex in treino:
        tok = ex.get("tokens")
        if not isinstance(tok, dict) or "input_ids" not in tok or tok.get("excesso"):
            continue
        ouro = ex.get("ouro")
        comps = ouro.componentes if ouro is not None else []
        rotulo = comps[0].decisao if len(comps) == 1 else "multi"
        amostras.append((rotulo, tok))
        if incluir_ascii:
            tok_ascii = ex.get("tokens_ascii")
            if isinstance(tok_ascii, dict) and "input_ids" in tok_ascii and not tok_ascii.get("excesso"):
                amostras.append((rotulo, tok_ascii))
    if len(amostras) < 4:
        return None
    modo = modelo.training
    modelo.eval()
    dispositivo = _dispositivo_modelo(modelo)
    por_classe: dict[str, list[torch.Tensor]] = {}
    try:
        with torch.no_grad():
            for pos in range(0, len(amostras), max(1, tamanho_lote)):
                lote = amostras[pos : pos + max(1, tamanho_lote)]
                if hasattr(modelo, "codificar_lote_tokens"):
                    tensores = [
                        {k: tok[k].to(dispositivo) for k in ("input_ids", "attention_mask", "ordem_global")}
                        for _, tok in lote
                    ]
                    codificados = modelo.codificar_lote_tokens(tensores)
                else:
                    codificados = [
                        modelo.codificar_tokens(
                            **{k: tok[k].to(dispositivo) for k in ("input_ids", "attention_mask", "ordem_global")}
                        )
                        for _, tok in lote
                    ]
                for (rotulo, tok), (estados, _) in zip(lote, codificados, strict=True):
                    emb_np = extrair_embedding_pergunta(estados, tok)
                    if emb_np is None:
                        continue
                    v = torch.from_numpy(emb_np).double()
                    if normalizar_l2:
                        norma = float(torch.linalg.vector_norm(v).item())
                        if not math.isfinite(norma) or norma <= 1e-12:
                            continue
                        v = v / norma
                    por_classe.setdefault(rotulo, []).append(v)
    finally:
        modelo.train(modo)

    classes = sorted(por_classe)
    if not classes:
        return None
    medias_lista: list[torch.Tensor] = []
    residuos_lista: list[torch.Tensor] = []
    for c in classes:
        mat = torch.stack(por_classe[c], dim=0)
        k_c = max(1, int((subcentroides_por_classe or {}).get(c, 1)))
        centros, atrib = _kmeans_deterministico(mat, k_c)
        medias_lista.append(centros)
        residuos_lista.append(mat - centros[atrib])
    medias = torch.cat(medias_lista, dim=0)
    residuos = torch.cat(residuos_lista, dim=0)
    if residuos.shape[0] < 2:
        return None
    dim = residuos.shape[1]
    denom = max(1, residuos.shape[0] - int(medias.shape[0]))
    cov = (residuos.T @ residuos) / float(denom)
    escala = float(torch.trace(cov).item()) / float(dim)
    ident = torch.eye(dim, dtype=torch.float64)
    if not math.isfinite(escala) or escala <= 0.0:
        cov_reg = ident * 1e-4
    else:
        cov_reg = (1.0 - float(shrinkage)) * cov + (float(shrinkage) * escala + 1e-6) * ident
    try:
        prec = torch.linalg.inv(cov_reg)
    except RuntimeError:
        prec = torch.linalg.pinv(cov_reg)
    prec = 0.5 * (prec + prec.T)
    saida_mah: dict = {
        "medias": medias.float().contiguous(),
        "precisao": prec.float().contiguous(),
    }
    if normalizar_l2:
        saida_mah["normalizar_l2"] = True
    return saida_mah


def _registrar_checkpoint_epoca(
    *,
    epoca: int,
    modelo,
    otimizador,
    scheduler,
    historico: list[dict],
    config: dict,
    hashes: dict,
    versoes: dict,
    dev: dict,
    melhor: dict | None,
    saida: Path,
    estado_group_dro: dict[str, float] | None = None,
) -> dict:
    dispositivo_atual = _dispositivo_modelo(modelo)
    checkpoint = {
        "epoca": epoca,
        "modelo": _estado_para_cpu(modelo.state_dict()),
        "otimizador": _estado_para_cpu(otimizador.state_dict()),
        "scheduler": _estado_para_cpu(scheduler.state_dict()) if scheduler is not None else None,
        "historico": list(historico),
        "rng_cpu": torch.get_rng_state(),
        "rng_python": random.getstate(),
        "rng_cuda": _rng_cuda_ativo(dispositivo_atual),
        **({"estado_group_dro": dict(estado_group_dro)} if estado_group_dro is not None else {}),
        "config": config,
        "versao_contrato": config.get("versao_contrato", "1.0.0"),
        "classes_decisao": list(decisoes_para_versao(config.get("versao_contrato", "1.0.0"))),
        "revisao_tokenizer": config.get("revisao_tokenizer", config.get("revisao")),
        "limiares_epoca": config["candidatos_limiares"][0],
        "origem_limiares_epoca": {"papel": "desenvolvimento", "hash": hashes.get("manifesto_dev"),
                                   "config": hashes.get("config")},
        "hashes": hashes,
        "versoes": versoes,
        "desenvolvimento": dev,
        "supervisao": "spans_ouro_apenas_no_treino",
        "criterio_selecao_epoca": (
            "estrutura_composta; desempate_risco_estrito_por_pergunta; loss"
            if config.get("versao_contrato", "1.0.0") == "2.0.0"
            else "estrutura_composta; loss"
        ),
    }
    _salvar_torch_atomico(checkpoint, saida / "ultimo.pt")
    if melhor is None or _chave_selecao_epoca(dev) > _chave_selecao_epoca(melhor["desenvolvimento"]):
        melhor = checkpoint
        _salvar_torch_atomico(melhor, saida / "melhor.pt")
    return melhor


def _inicializar_ajuste(
    *,
    modelo,
    config: dict,
    saida: Path,
    hashes: dict,
    treino_len: int,
    retomar: bool,
):
    candidatos = [LimiaresNLU.model_validate(c) for c in config["candidatos_limiares"]]
    otimizador = criar_otimizador_nlu(modelo, config)
    scheduler = criar_scheduler_nlu(otimizador, config, treino_len)
    kwargs_dev: dict = {}
    if config.get("pesos_perda") is not None:
        kwargs_dev["pesos_perda"] = config["pesos_perda"]
    for flag in ("decodificacao_dag", "decodificacao_global_dag", "absorver_spans_ponte", "fallback_por_componente"):
        if bool(config.get(flag, False)):
            kwargs_dev[flag] = True

    epoca_inicial, historico, melhor, estado_group_dro = 1, [], None, None
    if retomar and (saida / "ultimo.pt").is_file() and (saida / "melhor.pt").is_file():
        epoca_inicial, historico, melhor, estado_group_dro = _restaurar_retomada(
            saida, modelo=modelo, otimizador=otimizador, scheduler=scheduler, config=config, hashes=hashes
        )
    elif retomar and any(saida.iterdir()):
        raise ValueError("diretório de retomada incompleto: ultimo.pt ou melhor.pt ausente")
    return candidatos, otimizador, scheduler, kwargs_dev, epoca_inicial, historico, melhor, estado_group_dro


def ajustar_nlu(
    modelo,
    treino: list[dict],
    desenvolvimento: list[dict],
    *,
    config: dict,
    saida: Path,
    hashes: dict,
    prazo_monotonic: float | None = None,
    ao_progresso=None,
    retomar: bool = False,
    dev_calibracao: list[dict] | None = None,
) -> dict:
    if not treino or not desenvolvimento:
        raise ValueError("treino e desenvolvimento devem ser não vazios")
    versao = config.get("versao_contrato", "1.0.0")
    if versao == "2.0.0" and (not dev_calibracao or not hashes.get("manifesto_dev_calibracao")):
        raise ValueError("K5 exige dev_calibracao separado com hash")
    if getattr(modelo, "versao_contrato", "1.0.0") != versao:
        raise ValueError("modelo e config têm versao_contrato incompatível")
    if dev_calibracao is not None:
        conjuntos = [treino, desenvolvimento, dev_calibracao]
        from itertools import combinations
        for a, b in combinations(conjuntos, 2):
            for campo in ("id", "familia_id"):
                if {getattr(e["ouro"], campo) for e in a} & {getattr(e["ouro"], campo) for e in b}:
                    raise ValueError(f"{campo} cruza papéis de treino/desenvolvimento/calibração")
    saida.mkdir(parents=True, exist_ok=True)
    if any(saida.iterdir()) and not retomar:
        raise ValueError("saída não está vazia")
    inicio_ajuste = time.monotonic()
    candidatos, otimizador, scheduler, kwargs_dev, epoca_inicial, historico, melhor, estado_group_dro = _inicializar_ajuste(
        modelo=modelo, config=config, saida=saida, hashes=hashes, treino_len=len(treino), retomar=retomar
    )
    if float(config.get("group_dro_eta", 0.0)) > 0.0 and estado_group_dro is None:
        grupos_trn = sorted({_grupo_dro_macro(ex) for ex in treino})
        estado_group_dro = {g: 1.0 / max(1, len(grupos_trn)) for g in grupos_trn}
    versoes = _versoes_ambiente()
    total_epocas = int(config["epocas"])

    def _atualizar_status(etapa: str, **extras) -> None:
        dados = {
            "etapa": etapa,
            "total_epocas": total_epocas,
            "tempo_s": round(time.monotonic() - inicio_ajuste, 2),
            "atualizado_em": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **extras,
        }
        _escrever_json_atomico(dados, saida / "status.json")
        if ao_progresso is not None:
            ao_progresso(etapa, dados)

    _atualizar_status("inicio_treino", epoca=epoca_inicial - 1, melhor_epoca=melhor["epoca"] if melhor else None)
    for epoca in range(epoca_inicial, total_epocas + 1):
        _verificar_prazo(prazo_monotonic, f"epoca_{epoca}")
        t_epoca = time.monotonic()
        exemplos_epoca = construir_epoca_estratificada(
            treino,
            alpha=config.get("amostragem_grupo_alpha"),
            semente=int(config.get("semente", 0)) + epoca,
        )
        kwargs_treino = _kwargs_epoca_treino(
            config, epoca=epoca, scheduler=scheduler, prazo_monotonic=prazo_monotonic, ao_progresso=ao_progresso
        )
        if estado_group_dro is not None:
            kwargs_treino["estado_group_dro"] = estado_group_dro
        loss = treinar_epoca_nlu(modelo, exemplos_epoca, otimizador, **kwargs_treino)
        if avaliar_desenvolvimento is _AVALIAR_DESENVOLVIMENTO_PADRAO and hasattr(modelo, "codificar_lote_tokens"):
            codificados_dev = _pre_codificar_desenvolvimento(modelo, desenvolvimento)
            dev = _avaliar_desenvolvimento_impl(
                modelo, desenvolvimento, candidatos[0], codificados=codificados_dev, **kwargs_dev
            )
        else:
            dev = avaliar_desenvolvimento(modelo, desenvolvimento, candidatos[0], **kwargs_dev)
        duracao_epoca = round(time.monotonic() - t_epoca, 2)
        historico.append({"epoca": epoca, "loss_treino": loss, "desenvolvimento": dev, "duracao_s": duracao_epoca})
        melhor = _registrar_checkpoint_epoca(
            epoca=epoca, modelo=modelo, otimizador=otimizador, scheduler=scheduler,
            historico=historico, config=config, hashes=hashes, versoes=versoes,
            dev=dev, melhor=melhor, saida=saida, estado_group_dro=estado_group_dro,
        )
        resumo_ultimo = _resumo_dev(dev)
        _atualizar_status(
            "treino",
            epoca=epoca,
            melhor_epoca=melhor["epoca"],
            loss_treino=round(float(loss), 6),
            duracao_epoca_s=duracao_epoca,
            ultimo_dev=resumo_ultimo,
            melhor_dev=_resumo_dev(melhor["desenvolvimento"]),
        )
        cadeia_txt = f"{resumo_ultimo['cadeia_exata']:.4f}" if resumo_ultimo["cadeia_exata"] is not None else "n/a"
        arestas_txt = f"{resumo_ultimo['arestas_f1']:.4f}" if resumo_ultimo["arestas_f1"] is not None else "n/a"
        _log_progresso(
            f"[nlu] epoca {epoca}/{total_epocas} | dt={duracao_epoca:.2f}s | "
            f"loss={loss:.4f} | dev_loss={dev['loss']:.4f} | cadeia={cadeia_txt} | "
            f"arestas_f1={arestas_txt} | melhor={melhor['epoca']}"
        )
        _liberar_memoria_cuda(_dispositivo_modelo(modelo))
        paciencia = config.get("paciencia_epocas")
        if paciencia is not None and (epoca - int(melhor["epoca"])) >= int(paciencia):
            _log_progresso(
                f"[nlu] parada antecipada na epoca {epoca}/{total_epocas} "
                f"(sem melhora ha {epoca - int(melhor['epoca'])} epocas; melhor={melhor['epoca']})"
            )
            break

    assert melhor is not None
    modelo.load_state_dict(melhor["modelo"])
    if (
        int(config.get("dfr_epocas", 0)) > 0
        and hasattr(modelo, "decisao")
        and hasattr(modelo, "_representar_spans")
    ):
        dfr_info = _reponderar_ultima_camada_dfr(
            modelo,
            treino,
            dev_alvo=dev_calibracao if dev_calibracao is not None else desenvolvimento,
            limiar_ref=candidatos[0],
            kwargs_dev=kwargs_dev,
            epocas=int(config.get("dfr_epocas", 0)),
            l2=float(config.get("dfr_l2", 0.2)),
            tamanho_lote=int(config.get("tamanho_lote", 32)),
            semente=int(config.get("semente", 0)),
        )
        melhor["dfr"] = dfr_info
        if dfr_info.get("aceito"):
            melhor["modelo"] = _estado_para_cpu(modelo.state_dict())
        _log_progresso(
            f"[nlu] dfr aceito={dfr_info.get('aceito')} | "
            f"cadeia={dfr_info.get('erm_cadeia')}->{dfr_info.get('dfr_cadeia')} | "
            f"indevidas={dfr_info.get('erm_indevidas')}->{dfr_info.get('dfr_indevidas')}"
        )
    temp_dec = float(config.get("temperatura_decisao", 1.0))
    if bool(config.get("calibrar_temperatura", False)):
        alvo_temp = dev_calibracao if dev_calibracao is not None else desenvolvimento
        temp_dec = _calibrar_temperatura_decisao(modelo, alvo_temp)
        config["temperatura_decisao"] = temp_dec
        melhor["config"]["temperatura_decisao"] = temp_dec
        _log_progresso(f"[nlu] temperatura_decisao calibrada={temp_dec:.2f}")
    if temp_dec != 1.0:
        kwargs_dev["temperatura_decisao"] = temp_dec
    _atualizar_status(
        "calibracao", epoca=melhor["epoca"], melhor_epoca=melhor["epoca"], candidato=0, total_candidatos=len(candidatos)
    )
    _log_progresso(f"[nlu] calibrando {len(candidatos)} limiares (melhor_epoca={melhor['epoca']})...")
    limiares, avaliacoes = _calibrar_limiares_cacheado(
        modelo, dev_calibracao if dev_calibracao is not None else desenvolvimento, candidatos, kwargs_dev=kwargs_dev,
        prazo_monotonic=prazo_monotonic, ao_progresso=ao_progresso,
        usar_metrica_canonica=bool(config.get("calibracao_metrica_canonica", True)),
    )
    tamanho_bank = int(config.get("knn_bank_tamanho", 1024 if config.get("cabecas_v7", False) else 0))
    knn_bank = (
        _construir_knn_bank(
            modelo,
            treino,
            tamanho_max=tamanho_bank,
            semente=int(config.get("semente", 0)),
            tamanho_lote=int(config.get("tamanho_lote", 32)),
        )
        if tamanho_bank > 0
        else None
    )
    knn_bank_np = knn_bank.float().numpy() if knn_bank is not None else None
    knn_k = int(config.get("knn_k", 10))
    incluir_ascii_mah = bool(config.get("mahalanobis_incluir_ascii", False))
    subcentroides_mah = config.get("mahalanobis_subcentroides")
    normalizar_l2_mah = bool(config.get("mahalanobis_normalizar_l2", False))
    mahalanobis_ood = (
        _ajustar_mahalanobis_ood(
            modelo,
            treino,
            shrinkage=float(config.get("mahalanobis_shrinkage", 0.05)),
            tamanho_lote=int(config.get("tamanho_lote", 32)),
            incluir_ascii=incluir_ascii_mah,
            subcentroides_por_classe=subcentroides_mah if isinstance(subcentroides_mah, dict) else None,
            normalizar_l2=normalizar_l2_mah,
        )
        if bool(config.get("usar_mahalanobis_ood", False))
        else None
    )
    mahalanobis_np = (
        {k: (v.numpy() if hasattr(v, "numpy") else v) for k, v in mahalanobis_ood.items()}
        if mahalanobis_ood is not None
        else None
    )
    if versao == "2.0.0":
        from .avaliacao_nlu_unificado import calibrar_politica_seletiva
        ouro_cal, previsoes_cal, confiancas_cal, energias_cal, dists_knn_cal, dists_mah_cal = [], [], [], [], [], []
        modo_conf = config.get("modo_confianca_seletiva", "minimo")
        modelo.eval()
        with torch.no_grad():
            for exemplo in dev_calibracao:
                kwargs_inf = {k: v for k, v in kwargs_dev.items() if k != "pesos_perda"}
                if knn_bank_np is not None:
                    kwargs_inf["incluir_embeddings_spans"] = True
                if mahalanobis_np is not None:
                    kwargs_inf["incluir_embedding_pergunta"] = True
                previsto, saidas, spans_cal = inferir_preparado(
                    modelo, exemplo["ouro"].entrada, exemplo["tokens"], limiares,
                    **kwargs_inf,
                )
                ouro_cal.append(exemplo["ouro"])
                previsoes_cal.append(previsto)
                confiancas_cal.append(
                    calcular_confianca_saidas(
                        saidas, spans_cal, limiares=limiares, modo_confianca=modo_conf,
                        temperatura_decisao=temp_dec,
                    )
                    if saidas is not None
                    else 0.0
                )
                if saidas is not None and spans_cal:
                    e_item = calcular_energia_decisoes(saidas, spans_cal, temperatura_decisao=temp_dec)
                    if e_item is not None:
                        energias_cal.append(e_item)
                    if knn_bank_np is not None and "embeddings_spans" in saidas:
                        d_item = calcular_distancia_knn(saidas["embeddings_spans"], knn_bank_np, k=knn_k)
                        if d_item is not None:
                            dists_knn_cal.append(d_item)
                if saidas is not None and mahalanobis_np is not None and "embedding_pergunta" in saidas:
                    m_item = calcular_distancia_mahalanobis(saidas["embedding_pergunta"], mahalanobis_np)
                    if m_item is not None:
                        dists_mah_cal.append(m_item)
                if (
                    incluir_ascii_mah
                    and mahalanobis_np is not None
                    and hasattr(modelo, "codificar_tokens")
                    and isinstance(exemplo.get("tokens_ascii"), dict)
                    and not exemplo["tokens_ascii"].get("excesso")
                ):
                    dispositivo_cal = _dispositivo_modelo(modelo)
                    tok_ascii = exemplo["tokens_ascii"]
                    args_ascii = {
                        k: tok_ascii[k].to(dispositivo_cal)
                        for k in ("input_ids", "attention_mask", "ordem_global")
                    }
                    estados_ascii, _ = modelo.codificar_tokens(**args_ascii)
                    emb_ascii = extrair_embedding_pergunta(estados_ascii, tok_ascii)
                    m_ascii = calcular_distancia_mahalanobis(emb_ascii, mahalanobis_np)
                    if m_ascii is not None:
                        dists_mah_cal.append(m_ascii)
        cal_cfg = dict(config.get("calibracao_seletiva", {}))
        preservar_ood = cal_cfg.pop("preservar_classes_seguras_ood", None)
        if preservar_ood is not None and not isinstance(preservar_ood, bool):
            raise ValueError("preservar_classes_seguras_ood deve ser booleano")
        quantil_knn = float(cal_cfg.pop("quantil_knn", 0.99))
        quantil_mah = float(cal_cfg.pop("quantil_mahalanobis", 0.995))
        for chave_seq in ("candidatos_max_comp", "candidatos_tau"):
            if isinstance(cal_cfg.get(chave_seq), list):
                cal_cfg[chave_seq] = tuple(cal_cfg[chave_seq])
        seletiva = calibrar_politica_seletiva(
            ouro_cal, previsoes_cal, confiancas_cal, **cal_cfg)
        if not seletiva["criterios_atendidos"] or seletiva["politica_selecionada"] is None:
            _escrever_json_atomico(
                {
                    **seletiva,
                    "melhor_epoca": melhor["epoca"],
                    "limiares_calibrados": limiares.model_dump(),
                    "calibracao_limiares": avaliacoes,
                    "historico": historico,
                },
                saida / "calibracao_reprovada.json",
            )
            raise ValueError("calibração seletiva K5 sem política elegível; checkpoint não promovido")
        pol_sel = dict(seletiva["politica_selecionada"])
        if preservar_ood is not None:
            pol_sel["preservar_classes_seguras_ood"] = bool(preservar_ood)
        tau_multi = _calibrar_limiar_confianca_multi(
            ouro_cal,
            previsoes_cal,
            confiancas_cal,
            politica_base=pol_sel,
            risco_maximo_indevidas=float(cal_cfg.get("risco_maximo_indevidas", 0.05)),
        )
        if tau_multi is not None:
            pol_sel["limiar_confianca_multi"] = tau_multi
        if dists_knn_cal and (bool(config.get("cabecas_v7", False)) or "knn_k" in config or "knn_bank_tamanho" in config):
            s_dists = sorted(dists_knn_cal)
            idx_q = min(len(s_dists) - 1, max(0, int(math.ceil(quantil_knn * len(s_dists))) - 1))
            tau_knn_cal = round(float(s_dists[idx_q]), 6)
            pol_sel["tau_knn"] = tau_knn_cal
            pol_sel["knn_k"] = knn_k
            melhor["tau_knn_cal"] = tau_knn_cal
        if dists_mah_cal and mahalanobis_ood is not None:
            s_mah = sorted(dists_mah_cal)
            idx_m = min(len(s_mah) - 1, max(0, int(math.ceil(quantil_mah * len(s_mah))) - 1))
            tau_mah_cal = round(1.05 * float(s_mah[idx_m]), 6)
            pol_sel["tau_mahalanobis"] = tau_mah_cal
            melhor["tau_mahalanobis_cal"] = tau_mah_cal
        melhor["politica_seletiva"] = pol_sel
        melhor["calibracao_seletiva"] = seletiva
    if knn_bank is not None:
        melhor["knn_bank"] = knn_bank
    if mahalanobis_ood is not None:
        melhor["mahalanobis_ood"] = mahalanobis_ood
    energia_p95 = (
        round(sorted(energias_cal)[min(len(energias_cal) - 1, int(0.95 * len(energias_cal)))], 4)
        if versao == "2.0.0" and energias_cal
        else None
    )
    melhor["limiares"] = limiares.model_dump()
    if energia_p95 is not None:
        melhor["energia_p95_cal"] = energia_p95
        if isinstance(melhor.get("politica_seletiva"), dict):
            melhor["politica_seletiva"] = {**melhor["politica_seletiva"], "limiar_energia": energia_p95}
    melhor["origem_limiares"] = {
        "papel": "dev_calibracao" if dev_calibracao is not None else "desenvolvimento",
        "hash": hashes.get("manifesto_dev_calibracao" if dev_calibracao is not None else "manifesto_dev"),
        "config": hashes.get("config"),
        "epoca": melhor["epoca"],
    }
    melhor["calibracao"] = avaliacoes
    _salvar_torch_atomico(melhor, saida / "melhor.pt")
    relatorio = {
        "melhor_epoca": melhor["epoca"],
        "limiares": limiares.model_dump(),
        "temperatura_decisao": temp_dec,
        **({"energia_p95_cal": energia_p95} if energia_p95 is not None else {}),
        "historico": historico,
        "hashes": hashes,
        "versoes": versoes,
        "desenvolvimento": next(a["metricas"] for a in avaliacoes if a["limiares"] == limiares.model_dump()),
        "limitacoes": [
            "Loss substituta end-to-end de seleção; sem calibração probabilística garantida.",
            "Não é avaliação confirmatória nem certificação de segurança.",
        ],
    }
    _escrever_json_atomico(relatorio, saida / "metricas.json")
    _atualizar_status(
        "concluido",
        epoca=melhor["epoca"],
        melhor_epoca=melhor["epoca"],
        limiares=limiares.model_dump(),
        melhor_dev=_resumo_dev(relatorio["desenvolvimento"]),
    )
    _log_progresso(
        f"[nlu] concluido em {time.monotonic() - inicio_ajuste:.2f}s | "
        f"melhor_epoca={melhor['epoca']} | cadeia={relatorio['desenvolvimento']['cadeia_exata']['taxa']:.4f}"
    )
    return relatorio
