"""Runtime NLU zero-torch: tokenização Rust (`tokenizers`) + OpenVINO + cabeças NumPy."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .contrato_nlu_unificado import (
    AnotacaoNLU,
    EntradaNLU,
    expandir_digitos_datas,
    segmentos_entrada,
)
from .decodificacao_nlu import LimiaresNLU, decodificar, extrair_embedding_pergunta, extrair_spans

_ERF_VEC = np.frompyfunc(math.erf, 1, 1)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _gelu_exato(x: np.ndarray) -> np.ndarray:
    erf_x = _ERF_VEC(x * _INV_SQRT2).astype(np.float32)
    return 0.5 * x * (1.0 + erf_x)


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _softmax(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    shifted = x64 - np.max(x64, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return (exp_x / np.sum(exp_x, axis=-1, keepdims=True)).astype(np.float32)


def _logsumexp(x: np.ndarray, axis: int = 0) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(x - m), axis=axis))


def _layernorm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    out = x @ weight.T
    return out + bias if bias is not None else out


def _codificar_rust(
    tokenizer: Any,
    texto: str,
    *,
    quebrar_digitos_datas: bool = False,
) -> tuple[list[int], list[tuple[int, int]]]:
    enc = tokenizer.encode(texto, add_special_tokens=False)
    ids = list(enc.ids)
    offsets = list(enc.offsets)
    if not ids:
        raise ValueError("segmento sem tokens")
    if len(ids) != len(offsets):
        raise ValueError("tokens e offsets com tamanhos diferentes")
    normalizados: list[tuple[int, int]] = []
    for inicio, fim in offsets:
        if not (0 <= inicio < fim <= len(texto)):
            raise ValueError("offset de token inválido")
        if texto[inicio:fim].strip():
            while inicio < fim and texto[inicio].isspace():
                inicio += 1
            while fim > inicio and texto[fim - 1].isspace():
                fim -= 1
        normalizados.append((inicio, fim))
    if quebrar_digitos_datas:
        return expandir_digitos_datas(
            texto,
            ids,
            normalizados,
            lambda sub: list(tokenizer.encode(sub, add_special_tokens=False).ids),
        )
    return ids, normalizados


def preparar_entrada_rust(
    entrada: EntradaNLU,
    tokenizer: Any,
    *,
    id_inicio: int,
    id_fim: int,
    id_pad: int,
    limite: int,
    orcamento_tokens: int,
    data_referencia: str | None = None,
    quebrar_digitos_datas: bool = False,
) -> dict:
    """Equivalente zero-torch de ``tokens_nlu.preparar_entrada`` usando ``tokenizers.Tokenizer``."""
    if isinstance(limite, bool) or not isinstance(limite, int) or limite < 3:
        raise ValueError("limite deve ser inteiro >= 3")
    if isinstance(orcamento_tokens, bool) or not isinstance(orcamento_tokens, int) or orcamento_tokens <= 0:
        raise ValueError("orçamento deve ser inteiro positivo")

    segmentos = segmentos_entrada(entrada, data_referencia=data_referencia)

    itens: list[tuple[int, dict | None]] = []
    global_ = 0
    for indice, (fonte, texto) in enumerate(segmentos):
        if indice:
            itens.append((id_fim, None))
        ids, offsets = _codificar_rust(
            tokenizer, texto, quebrar_digitos_datas=quebrar_digitos_datas
        )
        for id_, (inicio, fim) in zip(ids, offsets, strict=True):
            itens.append((id_, {
                "fonte": fonte,
                "inicio": inicio,
                "fim": fim,
                "texto": texto[inicio:fim],
                "global": global_,
            }))
            global_ += 1

    if not itens:
        raise ValueError("entrada sem tokens")

    capacidade = limite - 2
    blocos = [itens[i : i + capacidade] for i in range(0, len(itens), capacidade)]

    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    ordem_global: list[list[int]] = []
    mapa_tokens: list[list[dict | None]] = []
    tokens_reais = 0

    for bloco in blocos:
        ids_bloco = [id_inicio, *[item[0] for item in bloco], id_fim]
        ordem_bloco = [-1, *[item[1]["global"] if item[1] else -1 for item in bloco], -1]
        mapa_bloco = [None, *[item[1] for item in bloco], None]
        tokens_reais += len(ids_bloco)

        faltam = limite - len(ids_bloco)
        input_ids.append(ids_bloco + [id_pad] * faltam)
        attention_mask.append([1] * len(ids_bloco) + [0] * faltam)
        ordem_global.append(ordem_bloco + [-1] * faltam)
        mapa_tokens.append(mapa_bloco + [None] * faltam)

    return {
        "input_ids": np.asarray(input_ids, dtype=np.int64),
        "attention_mask": np.asarray(attention_mask, dtype=np.int64),
        "ordem_global": np.asarray(ordem_global, dtype=np.int64),
        "mapa_tokens": mapa_tokens,
        "excesso": tokens_reais > orcamento_tokens,
    }


def _recortar_bloco_ativo_np(
    input_ids: np.ndarray,
    attention_mask: np.ndarray,
    ordem_global: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ativos = (attention_mask != 0) | (ordem_global >= 0)
    if ativos.any() and input_ids.ndim == 2:
        col_ativos = np.flatnonzero(ativos.any(axis=0))
        comp_max = int(col_ativos[-1]) + 1
        if comp_max < input_ids.shape[1]:
            return input_ids[:, :comp_max], attention_mask[:, :comp_max], ordem_global[:, :comp_max]
    return input_ids, attention_mask, ordem_global


def _extrair_estados_ordenados_np(oculto: np.ndarray, ordem_global: np.ndarray) -> np.ndarray:
    dimensao = oculto.shape[-1]
    plano = oculto.reshape(-1, dimensao)
    ordem = ordem_global.reshape(-1)
    validos = ordem >= 0
    indices = ordem[validos]
    if indices.size:
        if len(set(indices.tolist())) != indices.size:
            raise ValueError("ordem global duplicada")
        n_tokens = int(indices.max()) + 1
        if sorted(indices.tolist()) != list(range(n_tokens)):
            raise ValueError("ordem global não contígua")
        saida = np.zeros((n_tokens, dimensao), dtype=plano.dtype)
        saida[indices] = plano[validos]
        return saida
    return np.zeros((0, dimensao), dtype=plano.dtype)


class MotorNLUNumPy:
    """Executor zero-torch de ``ModeloNLU`` sobre encoder OpenVINO + cabeças NumPy."""

    _POS_MAX = 15
    _DIST_MAX = 8
    _JANELA_GAP = 16

    def __init__(
        self,
        *,
        infer_request: Any,
        tokenizer: Any,
        pesos_heads: dict[str, np.ndarray],
        id_inicio: int,
        id_fim: int,
        id_pad: int,
        cabecas_v5: bool,
        cabecas_v6: bool,
        usar_crf: bool,
        versao_contrato: str,
        cabecas_v7: bool = False,
        logit_norm_tau: float | None = None,
        logit_norm_apenas_treino: bool = False,
        quebrar_digitos_datas: bool = False,
    ) -> None:
        self._req = infer_request
        self._tokenizer = tokenizer
        self._id_inicio = int(id_inicio)
        self._id_fim = int(id_fim)
        self._id_pad = int(id_pad)
        self.cabecas_v7 = bool(cabecas_v7)
        self.cabecas_v6 = bool(cabecas_v6 or self.cabecas_v7)
        self.cabecas_v5 = bool(cabecas_v5 or self.cabecas_v6)
        self.usar_crf = bool(usar_crf)
        self.versao_contrato = versao_contrato
        if logit_norm_tau is not None and (
            isinstance(logit_norm_tau, bool)
            or not isinstance(logit_norm_tau, (int, float))
            or not math.isfinite(logit_norm_tau)
            or logit_norm_tau <= 0.0
        ):
            raise ValueError("logit_norm_tau deve ser finito e positivo")
        self.logit_norm_tau = float(logit_norm_tau) if logit_norm_tau is not None else None
        self.logit_norm_apenas_treino = bool(logit_norm_apenas_treino)
        self.quebrar_digitos_datas = bool(quebrar_digitos_datas)
        self._w = {
            k: np.asarray(v, dtype=np.float32) if np.issubdtype(v.dtype, np.floating) else v
            for k, v in pesos_heads.items()
        }

    def _emitir_bio(self, estados: np.ndarray) -> np.ndarray:
        logits = _linear(estados, self._w["bio.weight"], self._w["bio.bias"])
        if not self.usar_crf or logits.shape[0] == 0:
            return logits
        logits_f = logits.astype(np.float32)
        trans = self._w["crf_bio.transicoes"] + self._w["crf_bio.mascara_trans"]
        inicio_ef = self._w["crf_bio.inicio"] + self._w["crf_bio.mascara_inicio"]
        fim_f = self._w["crf_bio.fim"]

        seq_len = logits_f.shape[0]
        alphas = [inicio_ef + logits_f[0]]
        for t in range(1, seq_len):
            passo = alphas[-1][:, None] + trans
            alphas.append(_logsumexp(passo, axis=0) + logits_f[t])
        alpha = np.stack(alphas, axis=0)
        log_z = _logsumexp(alpha[-1] + fim_f, axis=0)

        betas_rev = [fim_f]
        for t in range(seq_len - 2, -1, -1):
            passo = trans + (logits_f[t + 1] + betas_rev[-1])[None, :]
            betas_rev.append(_logsumexp(passo, axis=1))
        betas_rev.reverse()
        beta = np.stack(betas_rev, axis=0)
        return (alpha + beta - log_z).astype(np.float32)

    def _codificar_tokens(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        ordem_global: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        ids_c, mask_c, ord_c = _recortar_bloco_ativo_np(input_ids, attention_mask, ordem_global)
        saida = self._req.infer({"input_ids": ids_c, "attention_mask": mask_c})
        oculto = np.asarray(next(iter(saida.values())), dtype=np.float32)
        estados = _extrair_estados_ordenados_np(oculto, ord_c)
        return estados, self._emitir_bio(estados)

    def _vetor_gap_esquerdo(
        self,
        estados: np.ndarray,
        spans: list[tuple[int, int]],
        inicio: int,
    ) -> np.ndarray:
        fim_ant = max((f for _, f in spans if f <= inicio), default=max(0, inicio - self._JANELA_GAP))
        gap_ini = max(fim_ant, inicio - self._JANELA_GAP)
        if gap_ini < inicio:
            return np.mean(estados[gap_ini:inicio], axis=0)
        return self._w["emb_sem_gap"]

    def _vetor_gap_direito(
        self,
        estados: np.ndarray,
        spans: list[tuple[int, int]],
        fim: int,
    ) -> np.ndarray:
        n_tokens = int(estados.shape[0])
        ini_prox = min((i for i, _ in spans if i >= fim), default=min(n_tokens, fim + self._JANELA_GAP))
        gap_fim = min(ini_prox, fim + self._JANELA_GAP)
        if fim < gap_fim:
            return np.mean(estados[fim:gap_fim], axis=0)
        return self._w["emb_sem_gap_dir"]

    def _camada_contexto_spans(self, x: np.ndarray, prefix: str) -> np.ndarray:
        S, D = x.shape
        nhead = next(h for h in (8, 4, 2, 1) if D % h == 0)
        head_dim = D // nhead
        x_norm = _layernorm(x, self._w[prefix + "norm1.weight"], self._w[prefix + "norm1.bias"])
        qkv = _linear(
            x_norm,
            self._w[prefix + "self_attn.in_proj_weight"],
            self._w[prefix + "self_attn.in_proj_bias"],
        )
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(S, nhead, head_dim).transpose(1, 0, 2)
        k = k.reshape(S, nhead, head_dim).transpose(1, 0, 2)
        v = v.reshape(S, nhead, head_dim).transpose(1, 0, 2)
        attn_weights = _softmax((q @ k.transpose(0, 2, 1)) / math.sqrt(head_dim))
        attn_out = (attn_weights @ v).transpose(1, 0, 2).reshape(S, D)
        x = x + _linear(
            attn_out,
            self._w[prefix + "self_attn.out_proj.weight"],
            self._w[prefix + "self_attn.out_proj.bias"],
        )
        x_norm2 = _layernorm(x, self._w[prefix + "norm2.weight"], self._w[prefix + "norm2.bias"])
        ff1 = _relu(_linear(x_norm2, self._w[prefix + "linear1.weight"], self._w[prefix + "linear1.bias"]))
        return x + _linear(ff1, self._w[prefix + "linear2.weight"], self._w[prefix + "linear2.bias"])

    def _contexto_spans(self, x: np.ndarray) -> np.ndarray:
        # TransformerEncoderLayer(norm_first=True, activation=relu) multi-camada
        camada = 0
        while f"contexto_spans.layers.{camada}.norm1.weight" in self._w:
            x = self._camada_contexto_spans(x, f"contexto_spans.layers.{camada}.")
            camada += 1
        if "contexto_spans.norm.weight" in self._w:
            x = _layernorm(x, self._w["contexto_spans.norm.weight"], self._w["contexto_spans.norm.bias"])
        return x

    def _representar_spans(self, estados: np.ndarray, spans: list[tuple[int, int]]) -> np.ndarray:
        n_tokens, dimensao = estados.shape
        for inicio, fim in spans:
            if not (0 <= inicio < fim <= n_tokens):
                raise ValueError(f"span inválido: {(inicio, fim)}")
        if not spans:
            return np.zeros((0, dimensao), dtype=estados.dtype)

        representacoes = []
        for inicio, fim in spans:
            h_inicio = estados[inicio]
            h_fim = estados[fim - 1]
            if self.cabecas_v7:
                seq_span = estados[inicio:fim]
                attn_logits = _linear(
                    seq_span,
                    self._w["attn_span_nucleo.weight"],
                    self._w.get("attn_span_nucleo.bias"),
                ).squeeze(-1)
                pesos = _softmax(attn_logits)
                h_centro = np.sum(pesos[:, None] * seq_span, axis=0)
                partes = [
                    h_inicio,
                    h_fim,
                    h_centro,
                    self._vetor_gap_esquerdo(estados, spans, inicio),
                    self._vetor_gap_direito(estados, spans, fim),
                ]
            else:
                h_centro = np.mean(estados[inicio:fim], axis=0)
                partes = [h_inicio, h_fim, h_centro]
                if self.cabecas_v6:
                    partes.append(self._vetor_gap_esquerdo(estados, spans, inicio))
            cat = np.concatenate(partes, axis=-1)
            proj = _gelu_exato(_linear(cat, self._w["projecao_span.0.weight"], self._w["projecao_span.0.bias"]))
            proj = _layernorm(proj, self._w["projecao_span.2.weight"], self._w["projecao_span.2.bias"])
            representacoes.append(h_centro + proj)

        reunidos = np.stack(representacoes, axis=0)
        if self.cabecas_v7:
            reunidos = self._contexto_spans(reunidos)
        elif self.cabecas_v5:
            pos_ids = np.minimum(np.arange(len(spans), dtype=np.int64), self._POS_MAX)
            reunidos = self._contexto_spans(reunidos + self._w["emb_posicao_span.weight"][pos_ids])
        return reunidos

    def _calcular_logits_dependencia(self, reunidos: np.ndarray) -> np.ndarray:
        quantidade, dimensao = reunidos.shape
        if not quantidade:
            return np.zeros((0, 0), dtype=reunidos.dtype)

        dependente = np.broadcast_to(reunidos[:, None, :], (quantidade, quantidade, dimensao))
        prerequisito = np.broadcast_to(reunidos[None, :, :], (quantidade, quantidade, dimensao))
        if self.cabecas_v5:
            idx_i = np.arange(quantidade, dtype=np.int64)[:, None]
            idx_j = np.arange(quantidade, dtype=np.int64)[None, :]
            dist_ids = np.clip(idx_j - idx_i, -self._DIST_MAX, self._DIST_MAX) + self._DIST_MAX
            emb_dist = self._w["emb_distancia.weight"][dist_ids]
            pares_v5 = np.concatenate(
                [dependente, prerequisito, dependente * prerequisito, np.abs(dependente - prerequisito), emb_dist],
                axis=-1,
            ).reshape(quantidade * quantidade, -1)
            h_mlp = _gelu_exato(_linear(pares_v5, self._w["dependencia_v5.0.weight"], self._w["dependencia_v5.0.bias"]))
            logits_mlp = _linear(h_mlp, self._w["dependencia_v5.3.weight"], self._w["dependencia_v5.3.bias"])
        else:
            pares = np.concatenate([dependente, prerequisito], axis=-1).reshape(quantidade * quantidade, 2 * dimensao)
            h_mlp = _relu(_linear(pares, self._w["dependencia.0.weight"], self._w["dependencia.0.bias"]))
            logits_mlp = _linear(h_mlp, self._w["dependencia.2.weight"], self._w["dependencia.2.bias"])

        dep_base = _linear(reunidos, self._w["proj_dependente.weight"], self._w["proj_dependente.bias"])
        pre_base = _linear(reunidos, self._w["proj_prerequisito.weight"], self._w["proj_prerequisito.bias"])
        if self.cabecas_v6:
            dep_base = _layernorm(dep_base, self._w["norm_dependente.weight"], self._w["norm_dependente.bias"])
            pre_base = _layernorm(pre_base, self._w["norm_prerequisito.weight"], self._w["norm_prerequisito.bias"])

        dep_proj = np.broadcast_to(dep_base[:, None, :], (quantidade, quantidade, dimensao)).reshape(-1, dimensao)
        pre_proj = np.broadcast_to(pre_base[None, :, :], (quantidade, quantidade, dimensao)).reshape(-1, dimensao)
        w_bi = self._w["dependencia_bilinear.weight"][0]
        logits_bilinear = np.sum((dep_proj @ w_bi) * pre_proj, axis=-1, keepdims=True)
        if self.cabecas_v6:
            logits_bilinear = logits_bilinear / math.sqrt(dimensao)

        dependencias = (logits_mlp + logits_bilinear).reshape(quantidade, quantidade)
        np.fill_diagonal(dependencias, -1e9)
        return dependencias

    def prever_spans_e_embeddings(
        self, estados: np.ndarray, spans: list[tuple[int, int]]
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        reunidos = self._representar_spans(estados, spans)
        decisoes = _linear(reunidos, self._w["decisao.weight"], self._w["decisao.bias"])
        if self.logit_norm_tau is not None and not self.logit_norm_apenas_treino and decisoes.size:
            norma = np.maximum(np.linalg.norm(decisoes, axis=-1, keepdims=True), 1e-7)
            decisoes = (decisoes / (self.logit_norm_tau * norma)).astype(np.float32)
        dependencias = self._calcular_logits_dependencia(reunidos)
        return {"decisoes": decisoes, "dependencias": dependencias}, reunidos

    def prever_spans(self, estados: np.ndarray, spans: list[tuple[int, int]]) -> dict[str, np.ndarray]:
        saidas, _ = self.prever_spans_e_embeddings(estados, spans)
        return saidas

    def inferir(
        self,
        entrada: EntradaNLU,
        limiares: LimiaresNLU,
        *,
        limite: int,
        orcamento_tokens: int,
        decodificacao_dag: bool = False,
        decodificacao_global_dag: bool = False,
        absorver_spans_ponte: bool = False,
        fallback_por_componente: bool = False,
        data_referencia: str | None = None,
        temperatura_decisao: float = 1.0,
        incluir_embeddings_spans: bool = False,
        incluir_embedding_pergunta: bool = False,
    ) -> tuple[AnotacaoNLU, dict | None, list[tuple[int, int]]]:
        tokens = preparar_entrada_rust(
            entrada,
            self._tokenizer,
            id_inicio=self._id_inicio,
            id_fim=self._id_fim,
            id_pad=self._id_pad,
            limite=limite,
            orcamento_tokens=orcamento_tokens,
            data_referencia=data_referencia,
            quebrar_digitos_datas=self.quebrar_digitos_datas,
        )
        opcoes = {
            "versao_contrato": self.versao_contrato,
            "decodificacao_dag": decodificacao_dag,
            "decodificacao_global_dag": decodificacao_global_dag,
            "absorver_spans_ponte": absorver_spans_ponte,
            "fallback_por_componente": fallback_por_componente,
            "temperatura_decisao": temperatura_decisao,
        }
        if tokens["excesso"]:
            return decodificar(entrada, tokens, {}, limiares, **opcoes), None, []
        estados, bio = self._codificar_tokens(
            tokens["input_ids"], tokens["attention_mask"], tokens["ordem_global"]
        )
        primeira: dict[str, Any] = {"bio": bio}
        emb_pergunta = extrair_embedding_pergunta(estados, tokens) if incluir_embedding_pergunta else None
        if emb_pergunta is not None:
            primeira["embedding_pergunta"] = emb_pergunta
        try:
            spans = extrair_spans(entrada, tokens, bio, limiares)
        except ValueError:
            return decodificar(entrada, tokens, primeira, limiares, **opcoes), primeira, []
        saidas_spans, emb_spans = self.prever_spans_e_embeddings(estados, spans)
        segunda: dict[str, Any] = {"bio": bio, **saidas_spans}
        if incluir_embeddings_spans:
            segunda["embeddings_spans"] = emb_spans
        if emb_pergunta is not None:
            segunda["embedding_pergunta"] = emb_pergunta
        return decodificar(entrada, tokens, segunda, limiares, **opcoes), segunda, spans


__all__ = ["MotorNLUNumPy", "preparar_entrada_rust"]
