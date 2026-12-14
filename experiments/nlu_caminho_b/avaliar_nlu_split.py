"""Avalia um checkpoint NLU em um split AnotacaoNLU (Spans F1, Arestas F1, Cadeia exata, 5 classes, R1, k-NN e seletivo v5)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, EntradaNLU
from epidemai.nlu.decodificacao_nlu import (
    LimiaresNLU,
    PoliticaSeletivaNLU,
    aplicar_politica_seletiva,
    calcular_confianca_saidas,
    calcular_distancia_knn,
    calcular_distancia_mahalanobis,
    calcular_energia_decisoes,
)
from epidemai.nlu.inferencia_nlu import inferir_lote_preparado, inferir_preparado
from epidemai.nlu.modelo_nlu import ModeloNLU
from epidemai.nlu.tokens_nlu import preparar_entrada
from experiments.dataset_analitico.avaliacao_nlu_unificado import (
    _eh_execucao_indevida,
    avaliar_pedidos,
)


def carregar_modelo_nlu_checkpoint(
    ckpt_path: Path,
    modelo_dir: Path,
    config_path: Path,
) -> dict[str, Any]:
    """Carrega checkpoint NLU (v3.2/v4/v5/v7) com autodetecção de cabecas_v7, LogitNorm, dígitos e k-NN."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    ckpt_bytes = ckpt_path.read_bytes()
    sha256_ckpt = hashlib.sha256(ckpt_bytes).hexdigest()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    estado = ckpt["modelo"]
    cfg_ckpt = ckpt.get("config") if isinstance(ckpt.get("config"), dict) else {}

    enc_cfg = AutoConfig.from_pretrained(modelo_dir, local_files_only=True)
    encoder = AutoModel.from_config(enc_cfg)
    tokenizer = AutoTokenizer.from_pretrained(modelo_dir, local_files_only=True, use_fast=True)

    cabecas_v7 = bool(cfg_ckpt.get("cabecas_v7", cfg.get("cabecas_v7", False))) or "attn_span_nucleo.weight" in estado
    cabecas_v6 = bool(cfg_ckpt.get("cabecas_v6", cfg.get("cabecas_v6", False))) or cabecas_v7 or "emb_sem_gap" in estado
    cabecas_v5 = (
        bool(cfg_ckpt.get("cabecas_v5", cfg.get("cabecas_v5", False)))
        or cabecas_v6
        or any(k.startswith("contexto_spans.") for k in estado)
    )
    usar_crf = cfg_ckpt.get("usar_crf", cfg.get("usar_crf"))
    logit_norm_tau = cfg_ckpt.get("logit_norm_tau", cfg.get("logit_norm_tau", ckpt.get("logit_norm_tau")))
    logit_norm_apenas_treino = bool(
        cfg_ckpt.get("logit_norm_apenas_treino", cfg.get("logit_norm_apenas_treino", False))
    )

    kwargs_modelo: dict[str, Any] = {
        "versao_contrato": cfg_ckpt.get("versao_contrato", cfg.get("versao_contrato", "2.0.0")),
        "dimensao": encoder.config.hidden_size,
        "cabecas_v5": cabecas_v5,
        "cabecas_v6": cabecas_v6,
        "usar_crf": usar_crf,
    }
    if cabecas_v7:
        kwargs_modelo["cabecas_v7"] = True
    if logit_norm_tau is not None:
        kwargs_modelo["logit_norm_tau"] = float(logit_norm_tau)
    if logit_norm_apenas_treino:
        kwargs_modelo["logit_norm_apenas_treino"] = True

    modelo = ModeloNLU(encoder, **kwargs_modelo)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pesos_carregar = (
        {k: (v.float() if torch.is_floating_point(v) else v) for k, v in estado.items()}
        if dispositivo.type == "cpu"
        else estado
    )
    modelo.load_state_dict(pesos_carregar, strict=True)
    if dispositivo.type == "cpu":
        modelo.float()
    modelo.to(dispositivo).eval()

    limiares = LimiaresNLU.model_validate(ckpt["limiares"])
    knn_raw = ckpt.get("knn_bank")
    knn_bank_np = (
        knn_raw.detach().cpu().float().numpy()
        if isinstance(knn_raw, torch.Tensor)
        else (np.asarray(knn_raw, dtype=np.float32) if knn_raw is not None else None)
    )
    mah_raw = ckpt.get("mahalanobis_ood")
    mahalanobis_np: dict[str, Any] | None = None
    if isinstance(mah_raw, dict) and "medias" in mah_raw and "precisao" in mah_raw:
        mahalanobis_np = {
            k: v.detach().cpu().float().numpy() if isinstance(v, torch.Tensor) else np.asarray(v, dtype=np.float32)
            for k, v in (("medias", mah_raw["medias"]), ("precisao", mah_raw["precisao"]))
        }
        if bool(mah_raw.get("normalizar_l2", False)):
            mahalanobis_np["normalizar_l2"] = True

    pol_raw = ckpt.get("politica_seletiva")
    politica_seletiva: PoliticaSeletivaNLU | None = None
    if isinstance(pol_raw, dict):
        pol_dados = dict(pol_raw)
        if "limiar_energia" not in pol_dados and ckpt.get("energia_p95_cal") is not None:
            pol_dados["limiar_energia"] = float(ckpt["energia_p95_cal"])
        politica_seletiva = PoliticaSeletivaNLU.model_validate(pol_dados)

    cfg_efetivo = {
        **cfg,
        **{
            k: cfg_ckpt[k]
            for k in (
                "temperatura_decisao",
                "usar_data_referencia",
                "quebrar_digitos_datas",
                "decodificacao_dag",
                "decodificacao_global_dag",
                "absorver_spans_ponte",
                "fallback_por_componente",
                "modo_confianca_seletiva",
                "aplicar_gate_energia",
                "limiar_energia",
                "knn_k",
            )
            if k in cfg_ckpt
        },
        "cabecas_v5": cabecas_v5,
        "cabecas_v6": cabecas_v6,
        "cabecas_v7": cabecas_v7,
        "logit_norm_tau": float(logit_norm_tau) if logit_norm_tau is not None else None,
        "logit_norm_apenas_treino": logit_norm_apenas_treino,
        "quebrar_digitos_datas": bool(
            cfg_ckpt.get("quebrar_digitos_datas", cfg.get("quebrar_digitos_datas", False))
        ),
        "temperatura_decisao": float(cfg_ckpt.get("temperatura_decisao", cfg.get("temperatura_decisao", 1.0))),
    }
    return {
        "modelo": modelo,
        "tokenizer": tokenizer,
        "dispositivo": dispositivo,
        "limiares": limiares,
        "cfg_efetivo": cfg_efetivo,
        "knn_bank_np": knn_bank_np,
        "mahalanobis_np": mahalanobis_np,
        "politica_seletiva": politica_seletiva,
        "energia_p95_cal": ckpt.get("energia_p95_cal"),
        "tau_knn_cal": ckpt.get("tau_knn_cal"),
        "tau_mahalanobis_cal": ckpt.get("tau_mahalanobis_cal"),
        "sha256_ckpt": sha256_ckpt,
        "sha256_config": hashlib.sha256(config_path.read_bytes()).hexdigest(),
    }


def inferir_lote_nlu(
    bundle: dict[str, Any],
    entradas: list[EntradaNLU],
    *,
    datas_referencia: list[str | None] | None = None,
    tamanho_lote: int = 32,
) -> list[tuple]:
    """Executa inferência NLU em lote preservando `embeddings_spans` quando há `knn_bank`."""
    modelo = bundle["modelo"]
    tokenizer = bundle["tokenizer"]
    cfg_ef = bundle["cfg_efetivo"]
    limiares = bundle["limiares"]
    dispositivo = bundle["dispositivo"]
    quebrar_digitos = bool(cfg_ef.get("quebrar_digitos_datas", False))
    temp_dec = float(cfg_ef.get("temperatura_decisao", 1.0))

    dts = datas_referencia if datas_referencia is not None else [None] * len(entradas)
    tokens = [
        preparar_entrada(
            e,
            tokenizer,
            limite=cfg_ef["limite"],
            orcamento_tokens=cfg_ef["orcamento_tokens"],
            data_referencia=dt,
            quebrar_digitos_datas=quebrar_digitos,
        )
        for e, dt in zip(entradas, dts, strict=True)
    ]

    opcoes = {
        "decodificacao_dag": bool(cfg_ef.get("decodificacao_dag", False)),
        "decodificacao_global_dag": bool(cfg_ef.get("decodificacao_global_dag", False)),
        "absorver_spans_ponte": bool(cfg_ef.get("absorver_spans_ponte", False)),
        "fallback_por_componente": bool(cfg_ef.get("fallback_por_componente", False)),
        "temperatura_decisao": temp_dec,
    }

    precisa_knn = bundle["knn_bank_np"] is not None
    precisa_mah = bundle.get("mahalanobis_np") is not None
    with torch.inference_mode():
        if not (precisa_knn or precisa_mah):
            return inferir_lote_preparado(
                modelo,
                entradas,
                tokens,
                limiares,
                tamanho_lote=tamanho_lote,
                **opcoes,
            )

        codificados: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(entradas)
        if hasattr(modelo, "codificar_lote_tokens"):
            indices_validos = [i for i, tok in enumerate(tokens) if not tok["excesso"]]
            for pos in range(0, len(indices_validos), max(1, tamanho_lote)):
                sub_indices = indices_validos[pos : pos + max(1, tamanho_lote)]
                lote_tensores = [
                    {k: tokens[i][k].to(dispositivo) for k in ("input_ids", "attention_mask", "ordem_global")}
                    for i in sub_indices
                ]
                for idx_orig, cod in zip(sub_indices, modelo.codificar_lote_tokens(lote_tensores), strict=True):
                    codificados[idx_orig] = cod

        return [
            inferir_preparado(
                modelo,
                entrada,
                tok,
                limiares,
                codificado=cod,
                incluir_embeddings_spans=precisa_knn,
                incluir_embedding_pergunta=precisa_mah,
                **opcoes,
            )
            for entrada, tok, cod in zip(entradas, tokens, codificados, strict=True)
        ]


def aplicar_seletividade_lote(
    resultados: list[tuple],
    bundle: dict[str, Any],
    *,
    politica_override: PoliticaSeletivaNLU | None = None,
) -> tuple[list[AnotacaoNLU], list[dict[str, Any]], dict[str, Any]]:
    """Calcula confiança, energia livre, distância k-NN e aplica política seletiva v5."""
    cfg_ef = bundle["cfg_efetivo"]
    limiares = bundle["limiares"]
    knn_bank_np = bundle["knn_bank_np"]
    mahalanobis_np = bundle.get("mahalanobis_np")
    politica = politica_override or bundle["politica_seletiva"]
    temp_dec = float(cfg_ef.get("temperatura_decisao", 1.0))
    modo_conf = str(cfg_ef.get("modo_confianca_seletiva", "minimo"))
    knn_k = int((politica.knn_k if politica and politica.knn_k is not None else None) or cfg_ef.get("knn_k") or 10)
    lim_eng = (
        politica.limiar_energia
        if politica is not None and politica.limiar_energia is not None
        else bundle.get("energia_p95_cal")
    )
    gate_energia = (
        bool(cfg_ef["aplicar_gate_energia"])
        if "aplicar_gate_energia" in cfg_ef
        else (bool(politica.aplicar_gate_energia) if politica and politica.aplicar_gate_energia is not None else False)
    )

    energias: list[float] = []
    dists_knn: list[float] = []
    dists_mah: list[float] = []
    preds_sel: list[AnotacaoNLU] = []
    metas: list[dict[str, Any]] = []
    motivos = Counter()

    pol_efetiva = politica or PoliticaSeletivaNLU(limiar_confianca=0.0, max_componentes_aceitos=4, acao_fallback="clarificar")

    for pred, saidas_it, spans_it in resultados:
        pronta = pred.esclarecimento is None and saidas_it is not None and bool(spans_it)
        conf = (
            float(
                calcular_confianca_saidas(
                    saidas_it,
                    spans_it,
                    limiares=limiares,
                    modo_confianca=modo_conf,
                    temperatura_decisao=temp_dec,
                )
            )
            if pronta
            else 0.0
        )
        e_val = calcular_energia_decisoes(saidas_it, spans_it, temperatura_decisao=temp_dec) if pronta else None
        if e_val is not None:
            energias.append(e_val)
        d_val = (
            calcular_distancia_knn(
                saidas_it.get("embeddings_spans") if isinstance(saidas_it, dict) else None,
                knn_bank_np,
                k=knn_k,
            )
            if (pronta and knn_bank_np is not None)
            else None
        )
        if d_val is not None:
            dists_knn.append(d_val)
        m_val = (
            calcular_distancia_mahalanobis(
                saidas_it.get("embedding_pergunta") if isinstance(saidas_it, dict) else None,
                mahalanobis_np,
            )
            if mahalanobis_np is not None
            else None
        )
        if m_val is not None:
            dists_mah.append(m_val)

        ajustada, meta = aplicar_politica_seletiva(
            pred,
            confianca_cadeia=conf,
            politica=pol_efetiva,
            energia_max=e_val,
            limiar_energia=lim_eng,
            aplicar_gate_energia=gate_energia,
            distancia_knn=d_val,
            distancia_mahalanobis=m_val,
        )
        preds_sel.append(ajustada)
        metas.append(meta)
        motivos[meta["motivo_roteamento"]] += 1

    energias_ord = sorted(energias)
    dists_ord = sorted(dists_knn)
    mah_ord = sorted(dists_mah)
    tau_knn = pol_efetiva.tau_knn if pol_efetiva.tau_knn is not None else bundle.get("tau_knn_cal")
    tau_mah = (
        pol_efetiva.tau_mahalanobis
        if pol_efetiva.tau_mahalanobis is not None
        else bundle.get("tau_mahalanobis_cal")
    )
    n_aceitos = sum(1 for m in metas if m["aceito_seletivo"])
    n_total = len(metas)
    resumo = {
        "politica_disponivel": politica is not None,
        "politica": pol_efetiva.model_dump(),
        "cobertura_pct": round(100.0 * n_aceitos / n_total, 2) if n_total else 0.0,
        "n_aceitos": n_aceitos,
        "abstencoes": n_total - n_aceitos,
        "motivos_roteamento": dict(sorted(motivos.items())),
        "energia_ood": {
            "n": len(energias_ord),
            "p50": round(energias_ord[len(energias_ord) // 2], 4) if energias_ord else None,
            "p95": round(energias_ord[min(len(energias_ord) - 1, int(0.95 * len(energias_ord)))], 4)
            if energias_ord
            else None,
            "limiar_energia": lim_eng,
            "acima_limiar_pct": (
                round(100.0 * sum(1 for e in energias_ord if e > float(lim_eng)) / len(energias_ord), 2)
                if (energias_ord and lim_eng is not None)
                else None
            ),
        },
        "knn_ood": {
            "n": len(dists_ord),
            "knn_k": knn_k if knn_bank_np is not None else None,
            "tau_knn": tau_knn,
            "p50": round(dists_ord[len(dists_ord) // 2], 4) if dists_ord else None,
            "p95": round(dists_ord[min(len(dists_ord) - 1, int(0.95 * len(dists_ord)))], 4) if dists_ord else None,
            "acima_tau_pct": (
                round(100.0 * sum(1 for d in dists_ord if d > float(tau_knn)) / len(dists_ord), 2)
                if (dists_ord and tau_knn is not None)
                else None
            ),
        },
        "mahalanobis_ood": {
            "n": len(mah_ord),
            "tau_mahalanobis": tau_mah,
            "p50": round(mah_ord[len(mah_ord) // 2], 4) if mah_ord else None,
            "p95": round(mah_ord[min(len(mah_ord) - 1, int(0.95 * len(mah_ord)))], 4) if mah_ord else None,
            "acima_tau_pct": (
                round(100.0 * sum(1 for d in mah_ord if d > float(tau_mah)) / len(mah_ord), 2)
                if (mah_ord and tau_mah is not None)
                else None
            ),
        },
    }
    return preds_sel, metas, resumo


def avaliar_split(
    ckpt_path: Path,
    modelo_dir: Path,
    config_path: Path,
    split_path: Path,
    *,
    tamanho_lote: int = 32,
    datas_ref_path: Path | None = None,
    data_referencia_padrao: str | None = None,
) -> dict[str, Any]:
    bundle = carregar_modelo_nlu_checkpoint(ckpt_path, modelo_dir, config_path)
    cfg_ef = bundle["cfg_efetivo"]
    temp_dec = float(cfg_ef["temperatura_decisao"])
    usar_dt = bool(cfg_ef.get("usar_data_referencia", False))

    datas_ref: dict[str, str] = {}
    if datas_ref_path is not None and datas_ref_path.is_file():
        datas_ref = dict(json.loads(datas_ref_path.read_text(encoding="utf-8")))
    elif (split_path.parent / "datas_referencia_por_id.json").is_file():
        datas_ref = dict(json.loads((split_path.parent / "datas_referencia_por_id.json").read_text(encoding="utf-8")))

    refs = []
    for ln in split_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        refs.append(AnotacaoNLU.model_validate(obj["anotacao"] if "anotacao" in obj else obj))

    if usar_dt and data_referencia_padrao is None:
        faltantes = [r.id for r in refs if r.id not in datas_ref]
        if faltantes:
            raise ValueError(
                f"{len(faltantes)} itens do split sem data_referencia; passe --datas-ref ou --data-referencia YYYY-MM-DD"
            )

    entradas = [r.entrada for r in refs]
    dts = [
        (datas_ref.get(r.id) or data_referencia_padrao) if (usar_dt or data_referencia_padrao) else None
        for r in refs
    ]
    resultados = inferir_lote_nlu(bundle, entradas, datas_referencia=dts, tamanho_lote=tamanho_lote)
    preds = [r[0] for r in resultados]
    _, metas_sel, resumo_sel = aplicar_seletividade_lote(resultados, bundle)
    metricas = avaliar_pedidos(refs, preds)

    # Recalls das 5 classes (1-comp + componentes) e R1 (executar -> documental em familia_id inedito)
    matriz_1comp: dict[str, Counter[str]] = defaultdict(Counter)
    r1_tot = 0
    r1_doc = 0
    for ref, pred in zip(refs, preds, strict=True):
        if len(ref.componentes) == 1:
            esp = ref.componentes[0].decisao
            if pred.esclarecimento is not None or not pred.componentes:
                obt = "absteve"
            elif len(pred.componentes) > 1:
                obt = "multi"
            else:
                obt = pred.componentes[0].decisao
            matriz_1comp[esp][obt] += 1
            if "inedito" in ref.familia_id:
                r1_tot += 1
                if obt == "documental":
                    r1_doc += 1

    recalls_5 = {}
    for cls in ("executar", "clarificar", "fora_escopo", "nao_respondível", "documental"):
        tot = sum(matriz_1comp[cls].values())
        recalls_5[cls] = round(100.0 * matriz_1comp[cls].get(cls, 0) / tot, 2) if tot else 0.0

    # Todos os componentes casados (IoU >= 0.5) — mede generalização além de 1-comp
    matriz_todos: dict[str, Counter[str]] = defaultdict(Counter)
    for ref, pred in zip(refs, preds, strict=True):
        if pred.esclarecimento is not None:
            continue
        for rc in ref.componentes:
            melhor_iou, melhor_pc = 0.0, None
            for pc in pred.componentes:
                inter = max(0, min(rc.trecho.fim, pc.trecho.fim) - max(rc.trecho.inicio, pc.trecho.inicio))
                uniao = max(rc.trecho.fim, pc.trecho.fim) - min(rc.trecho.inicio, pc.trecho.inicio)
                iou = inter / uniao if uniao > 0 else 0.0
                if iou > melhor_iou:
                    melhor_iou, melhor_pc = iou, pc
            if melhor_pc is not None and melhor_iou >= 0.5:
                matriz_todos[rc.decisao][melhor_pc.decisao] += 1
            else:
                matriz_todos[rc.decisao]["sem_match"] += 1

    # Quebra por aridade e por família
    por_aridade: dict[str, Any] = {}
    for ar in sorted({len(r.componentes) for r in refs}):
        idx = [i for i, r in enumerate(refs) if len(r.componentes) == ar]
        m_ar = avaliar_pedidos([refs[i] for i in idx], [preds[i] for i in idx])["canonico"]
        por_aridade[f"{ar}c"] = {
            "n": len(idx),
            "spans_f1_pct": round(100.0 * float(m_ar["spans"]["f1"]), 2),
            "arestas_f1_pct": round(100.0 * float(m_ar["arestas"]["f1"]), 2) if m_ar["arestas"]["f1"] is not None else None,
            "cadeia_exata_pct": round(100.0 * float(m_ar["cadeia_exata"]["taxa"]), 2),
        }

    por_familia: dict[str, Any] = {}
    for fam in sorted({r.familia_id for r in refs}):
        idx = [i for i, r in enumerate(refs) if r.familia_id == fam]
        m_fam = avaliar_pedidos([refs[i] for i in idx], [preds[i] for i in idx])["canonico"]
        por_familia[fam] = {
            "n": len(idx),
            "cadeia_exata_pct": round(100.0 * float(m_fam["cadeia_exata"]["taxa"]), 2),
            "arestas_f1_pct": round(100.0 * float(m_fam["arestas"]["f1"]), 2) if m_fam["arestas"]["f1"] is not None else None,
        }

    # Métricas entre aceitos pela política seletiva v5
    idx_aceitos = [i for i, m in enumerate(metas_sel) if m["aceito_seletivo"]]
    if idx_aceitos:
        m_aceitos = avaliar_pedidos([refs[i] for i in idx_aceitos], [preds[i] for i in idx_aceitos])["canonico"]
        cadeia_aceitos_pct = round(100.0 * float(m_aceitos["cadeia_exata"]["taxa"]), 2)
        indev_aceitos = sum(int(_eh_execucao_indevida(refs[i], preds[i])) for i in idx_aceitos)
    else:
        cadeia_aceitos_pct = 0.0
        indev_aceitos = 0

    can = metricas["canonico"]
    return {
        "n": len(refs),
        "sha256_ckpt": bundle["sha256_ckpt"],
        "sha256_config": bundle["sha256_config"],
        "sha256_split": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "cabecas_v7": cfg_ef["cabecas_v7"],
        "quebrar_digitos_datas": cfg_ef["quebrar_digitos_datas"],
        "logit_norm_tau": cfg_ef["logit_norm_tau"],
        "temperatura_decisao": temp_dec,
        "energia_ood": resumo_sel["energia_ood"],
        "knn_ood": resumo_sel["knn_ood"],
        "mahalanobis_ood": resumo_sel["mahalanobis_ood"],
        "seletivo_v5": {
            **{k: v for k, v in resumo_sel.items() if k not in ("energia_ood", "knn_ood", "mahalanobis_ood")},
            "cadeia_exata_aceitos_pct": cadeia_aceitos_pct,
            "execucoes_indevidas_aceitos": indev_aceitos,
        },
        "spans_f1_pct": round(100.0 * float(can["spans"]["f1"]), 2) if can["spans"]["f1"] is not None else None,
        "arestas_f1_pct": round(100.0 * float(can["arestas"]["f1"]), 2) if can["arestas"]["f1"] is not None else None,
        "cadeia_exata_pct": round(100.0 * float(can["cadeia_exata"]["taxa"]), 2),
        "cadeia_tolerante_pct": round(100.0 * float(metricas["cadeia_tolerante"]["taxa"]), 2),
        "recalls_5_classes_pct": recalls_5,
        "recalls_todos_componentes_pct": {
            cls: round(100.0 * matriz_todos[cls].get(cls, 0) / sum(matriz_todos[cls].values()), 2)
            if sum(matriz_todos[cls].values())
            else 0.0
            for cls in ("executar", "clarificar", "fora_escopo", "nao_respondível", "documental")
        },
        "r1_inedito_para_documental": {
            "contagem": r1_doc,
            "total": r1_tot,
            "taxa_pct": round(100.0 * r1_doc / r1_tot, 2) if r1_tot else 0.0,
        },
        "por_aridade": por_aridade,
        "por_familia": por_familia,
        "matriz_1comp": {k: dict(v) for k, v in sorted(matriz_1comp.items())},
        "matriz_todos_componentes": {k: dict(v) for k, v in sorted(matriz_todos.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Avalia checkpoint NLU em split AnotacaoNLU.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--modelo-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--datas-ref", type=Path, default=None)
    parser.add_argument("--data-referencia", type=str, default=None)
    parser.add_argument("--tamanho-lote", type=int, default=32)
    parser.add_argument("--saida", type=Path, default=None)
    args = parser.parse_args()

    res = avaliar_split(
        args.ckpt,
        args.modelo_dir,
        args.config,
        args.split,
        tamanho_lote=args.tamanho_lote,
        datas_ref_path=args.datas_ref,
        data_referencia_padrao=args.data_referencia,
    )
    if args.saida is not None:
        args.saida.parent.mkdir(parents=True, exist_ok=True)
        args.saida.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
