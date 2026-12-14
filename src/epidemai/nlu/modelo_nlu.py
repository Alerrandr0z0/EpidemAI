"""Encoder compartilhado com cabeças de BIO, decisão e dependências."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .contrato_nlu_unificado import decisoes_para_versao


def _recortar_bloco_ativo(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    ordem_global: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Remove colunas finais que sejam apenas padding ao longo de todos os blocos."""
    if input_ids.shape != ordem_global.shape or input_ids.shape != attention_mask.shape:
        raise ValueError("input_ids, attention_mask e ordem_global devem ter a mesma forma")

    ativos = (attention_mask != 0) | (ordem_global >= 0)
    if ativos.any() and input_ids.ndim == 2:
        comp_max = int(ativos.any(dim=0).nonzero(as_tuple=False)[-1].item()) + 1
        if comp_max < input_ids.shape[1]:
            return input_ids[:, :comp_max], attention_mask[:, :comp_max], ordem_global[:, :comp_max]
    return input_ids, attention_mask, ordem_global


def _extrair_estados_ordenados(
    oculto: torch.Tensor,
    ordem_global: torch.Tensor,
) -> torch.Tensor:
    """Reordena tokens válidos pela posição global descartando especiais e padding."""
    dimensao = oculto.shape[-1]
    plano = oculto.reshape(-1, dimensao)
    ordem = ordem_global.reshape(-1)
    validos = ordem >= 0
    indices = ordem[validos]

    if indices.numel():
        if len(set(indices.tolist())) != indices.numel():
            raise ValueError("ordem global duplicada")
        n_tokens = int(indices.max().item()) + 1
        if sorted(indices.tolist()) != list(range(n_tokens)):
            raise ValueError("ordem global não contígua")
        return plano.new_zeros((n_tokens, dimensao)).index_copy(0, indices, plano[validos])
    return plano.new_zeros((0, dimensao))


class CRFLinealBIO(nn.Module):
    """Camada CRF linear-chain leve para emitir log-marginais estruturadas B-I-O."""

    _PENALIDADE_ILEGAL = -1e4

    def __init__(self) -> None:
        super().__init__()
        self.inicio = nn.Parameter(torch.zeros(3))
        self.fim = nn.Parameter(torch.zeros(3))
        self.transicoes = nn.Parameter(torch.zeros(3, 3))
        mascara_inicio = torch.tensor([0.0, 0.0, self._PENALIDADE_ILEGAL], dtype=torch.float32)
        mascara_trans = torch.zeros((3, 3), dtype=torch.float32)
        mascara_trans[0, 2] = self._PENALIDADE_ILEGAL
        self.register_buffer("mascara_inicio", mascara_inicio)
        self.register_buffer("mascara_trans", mascara_trans)

    def _forward_log_z(
        self,
        logits_f: torch.Tensor,
        trans: torch.Tensor,
        inicio_efetivo: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alphas = [inicio_efetivo + logits_f[0]]
        for t in range(1, logits_f.shape[0]):
            passo = alphas[-1].unsqueeze(1) + trans
            alphas.append(torch.logsumexp(passo, dim=0) + logits_f[t])
        alpha = torch.stack(alphas, dim=0)
        log_z = torch.logsumexp(alpha[-1] + self.fim.float(), dim=0)
        return alpha, log_z

    def _backward(self, logits_f: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
        betas_rev = [self.fim.float()]
        for t in range(logits_f.shape[0] - 2, -1, -1):
            passo = trans + (logits_f[t + 1] + betas_rev[-1]).unsqueeze(0)
            betas_rev.append(torch.logsumexp(passo, dim=1))
        betas_rev.reverse()
        return torch.stack(betas_rev, dim=0)

    def forward(self, emissoes: torch.Tensor) -> torch.Tensor:
        """Retorna log P(y_t = c | x) via forward-backward exato em float32."""
        if emissoes.ndim != 2 or emissoes.shape[1] != 3:
            raise ValueError("emissões BIO devem ter forma (L, 3)")
        if emissoes.shape[0] == 0:
            return emissoes
        logits_f = emissoes.float()
        trans = self.transicoes.float() + self.mascara_trans
        inicio_efetivo = self.inicio.float() + self.mascara_inicio
        alpha, log_z = self._forward_log_z(logits_f, trans, inicio_efetivo)
        beta = self._backward(logits_f, trans)
        return (alpha + beta - log_z).to(dtype=emissoes.dtype)


def _validar_logit_norm_tau(valor: float | None) -> float | None:
    if valor is None:
        return None
    if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not math.isfinite(valor) or valor <= 0.0:
        raise ValueError("logit_norm_tau deve ser finito e positivo")
    return float(valor)


class ModeloNLU(nn.Module):
    """Um encoder e três saídas: limites, decisões por span e arestas."""

    _POS_MAX = 15
    _DIST_MAX = 8
    _JANELA_GAP = 16

    def __init__(
        self,
        encoder: nn.Module,
        dimensao: int,
        *,
        cabecas_v5: bool = False,
        cabecas_v6: bool = False,
        cabecas_v7: bool = False,
        usar_crf: bool | None = None,
        versao_contrato: str = "1.0.0",
        logit_norm_tau: float | None = None,
        logit_norm_apenas_treino: bool = False,
        p_gap_dropout: float = 0.0,
    ):
        super().__init__()
        if (
            isinstance(p_gap_dropout, bool)
            or not isinstance(p_gap_dropout, (int, float))
            or not math.isfinite(p_gap_dropout)
            or not (0.0 <= float(p_gap_dropout) <= 0.8)
        ):
            raise ValueError("p_gap_dropout deve estar em [0, 0.8]")
        self.p_gap_dropout = float(p_gap_dropout)
        self.encoder = encoder
        self.versao_contrato = versao_contrato
        self.classes_decisao = decisoes_para_versao(versao_contrato)
        self.cabecas_v7 = bool(cabecas_v7)
        self.cabecas_v6 = bool(cabecas_v6 or self.cabecas_v7)
        self.cabecas_v5 = bool(cabecas_v5 or self.cabecas_v6)
        self.usar_crf = bool(self.cabecas_v6 if usar_crf is None else usar_crf)
        self.logit_norm_tau = _validar_logit_norm_tau(logit_norm_tau)
        self.logit_norm_apenas_treino = bool(logit_norm_apenas_treino)
        self.bio = nn.Linear(dimensao, 3)
        if self.usar_crf:
            self.crf_bio = CRFLinealBIO()
        self.decisao = nn.Linear(dimensao, len(self.classes_decisao))
        fator_span = 5 if self.cabecas_v7 else (4 if self.cabecas_v6 else 3)
        self.projecao_span = nn.Sequential(
            nn.Linear(fator_span * dimensao, dimensao),
            nn.GELU(),
            nn.LayerNorm(dimensao),
        )
        self.proj_dependente = nn.Linear(dimensao, dimensao)
        self.proj_prerequisito = nn.Linear(dimensao, dimensao)
        self.dependencia_bilinear = nn.Bilinear(dimensao, dimensao, 1, bias=False)
        self._inicializar_cabecas_relacionais(dimensao)

    def _inicializar_cabecas_relacionais(self, dimensao: int) -> None:
        if self.cabecas_v5:
            nhead = next(h for h in (8, 4, 2, 1) if dimensao % h == 0)
            dim_dist = max(4, dimensao // 4)
            dim_oculta_dep = max(16, dimensao // 2)
            if not self.cabecas_v7:
                self.emb_posicao_span = nn.Embedding(self._POS_MAX + 1, dimensao)
            camada = nn.TransformerEncoderLayer(
                d_model=dimensao,
                nhead=nhead,
                dim_feedforward=dimensao,
                dropout=0.25,
                batch_first=True,
                norm_first=True,
            )
            norm_final = nn.LayerNorm(dimensao) if self.cabecas_v6 else None
            num_layers = 2 if self.cabecas_v7 else 1
            self.contexto_spans = nn.TransformerEncoder(
                camada, num_layers=num_layers, norm=norm_final, enable_nested_tensor=False,
            )
            self.emb_distancia = nn.Embedding(2 * self._DIST_MAX + 1, dim_dist)
            self.dependencia_v5 = nn.Sequential(
                nn.Linear(4 * dimensao + dim_dist, dim_oculta_dep),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(dim_oculta_dep, 1),
            )
            if self.cabecas_v6:
                self.emb_sem_gap = nn.Parameter(torch.zeros(dimensao))
                if not self.cabecas_v7:
                    nn.init.normal_(self.emb_posicao_span.weight, mean=0.0, std=0.02)
                nn.init.normal_(self.emb_distancia.weight, mean=0.0, std=0.02)
                self.norm_dependente = nn.LayerNorm(dimensao)
                self.norm_prerequisito = nn.LayerNorm(dimensao)
            if self.cabecas_v7:
                self.attn_span_nucleo = nn.Linear(dimensao, 1)
                self.emb_sem_gap_dir = nn.Parameter(torch.zeros(dimensao))
                self.relacao_temporal = nn.Linear(2 * dimensao, 4)
        else:
            self.dependencia = nn.Sequential(
                nn.Linear(2 * dimensao, dimensao),
                nn.ReLU(),
                nn.Linear(dimensao, 1),
            )

    def _emitir_bio(self, estados: torch.Tensor) -> torch.Tensor:
        logits = self.bio(estados)
        return self.crf_bio(logits) if self.usar_crf else logits

    def codificar_tokens(self, input_ids, attention_mask, ordem_global) -> tuple[torch.Tensor, torch.Tensor]:
        """Executa o encoder uma vez e retorna (estados_ordenados, logits_bio)."""
        input_ids, attention_mask, ordem_global = _recortar_bloco_ativo(
            input_ids, attention_mask, ordem_global,
        )
        saida = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        oculto = saida[0] if isinstance(saida, tuple) else saida.last_hidden_state
        estados = _extrair_estados_ordenados(oculto, ordem_global)
        return estados, self._emitir_bio(estados)

    def codificar_lote_tokens(
        self,
        lote: list[dict[str, torch.Tensor]],
        *,
        pad_token_id: int = 0,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Codifica múltiplos exemplos em uma única passada do encoder com padding dinâmico."""
        if not lote:
            return []
        if len(lote) == 1:
            return [self.codificar_tokens(**lote[0])]

        recortados = [
            _recortar_bloco_ativo(
                item["input_ids"], item["attention_mask"], item["ordem_global"],
            )
            for item in lote
        ]
        comp_max = max(ids.shape[1] for ids, _, _ in recortados)
        ids_lote, mask_lote, ordens_recortadas, blocos_por_item = [], [], [], []

        for ids, mask, ordem in recortados:
            faltam = comp_max - ids.shape[1]
            if faltam:
                ids = F.pad(ids, (0, faltam), value=int(pad_token_id))
                mask = F.pad(mask, (0, faltam), value=0)
                ordem = F.pad(ordem, (0, faltam), value=-1)
            ids_lote.append(ids)
            mask_lote.append(mask)
            ordens_recortadas.append(ordem)
            blocos_por_item.append(ids.shape[0])

        saida = self.encoder(
            input_ids=torch.cat(ids_lote, dim=0),
            attention_mask=torch.cat(mask_lote, dim=0),
        )
        oculto_total = saida[0] if isinstance(saida, tuple) else saida.last_hidden_state
        partes = torch.split(oculto_total, blocos_por_item, dim=0)

        resultados: list[tuple[torch.Tensor, torch.Tensor]] = []
        for oculto_item, ordem_item in zip(partes, ordens_recortadas, strict=True):
            estados_item = _extrair_estados_ordenados(oculto_item, ordem_item)
            resultados.append((estados_item, self._emitir_bio(estados_item)))
        return resultados

    def _vetor_gap_esquerdo(
        self,
        estados: torch.Tensor,
        spans: list[tuple[int, int]],
        inicio: int,
    ) -> torch.Tensor:
        fim_ant = max((f for _, f in spans if f <= inicio), default=max(0, inicio - self._JANELA_GAP))
        gap_ini = max(fim_ant, inicio - self._JANELA_GAP)
        if gap_ini < inicio:
            return estados[gap_ini:inicio].mean(dim=0)
        return self.emb_sem_gap.to(dtype=estados.dtype)

    def _vetor_gap_direito(
        self,
        estados: torch.Tensor,
        spans: list[tuple[int, int]],
        fim: int,
    ) -> torch.Tensor:
        n_tokens = estados.shape[0]
        ini_prox = min((i for i, _ in spans if i >= fim), default=min(n_tokens, fim + self._JANELA_GAP))
        gap_fim = min(ini_prox, fim + self._JANELA_GAP)
        if fim < gap_fim:
            return estados[fim:gap_fim].mean(dim=0)
        return self.emb_sem_gap_dir.to(dtype=estados.dtype)

    def _representar_spans(self, estados: torch.Tensor, spans: list[tuple[int, int]]) -> torch.Tensor:
        n_tokens, dimensao = estados.shape
        for inicio, fim in spans:
            if not (0 <= inicio < fim <= n_tokens):
                raise ValueError(f"span inválido: {(inicio, fim)}")
        if not spans:
            return estados.new_zeros((0, dimensao))

        representacoes = []
        for inicio, fim in spans:
            h_inicio = estados[inicio]
            h_fim = estados[fim - 1]
            usar_gap_esq = not (
                self.training
                and self.p_gap_dropout > 0.0
                and float(torch.rand((), device=estados.device).item()) < self.p_gap_dropout
            )
            gap_esq = (
                self._vetor_gap_esquerdo(estados, spans, inicio)
                if usar_gap_esq
                else self.emb_sem_gap.to(dtype=estados.dtype)
            )
            if self.cabecas_v7:
                usar_gap_dir = not (
                    self.training
                    and self.p_gap_dropout > 0.0
                    and float(torch.rand((), device=estados.device).item()) < self.p_gap_dropout
                )
                gap_dir = (
                    self._vetor_gap_direito(estados, spans, fim)
                    if usar_gap_dir
                    else self.emb_sem_gap_dir.to(dtype=estados.dtype)
                )
                seq_span = estados[inicio:fim]
                pesos = torch.softmax(self.attn_span_nucleo(seq_span).squeeze(-1), dim=0)
                h_centro = (pesos.unsqueeze(-1) * seq_span).sum(dim=0)
                partes = [
                    h_inicio,
                    h_fim,
                    h_centro,
                    gap_esq,
                    gap_dir,
                ]
            else:
                h_centro = estados[inicio:fim].mean(dim=0)
                partes = [h_inicio, h_fim, h_centro]
                if self.cabecas_v6:
                    partes.append(gap_esq)
            representacoes.append(h_centro + self.projecao_span(torch.cat(partes, dim=-1)))
        reunidos = torch.stack(representacoes)
        if self.cabecas_v7:
            reunidos = self.contexto_spans(reunidos.unsqueeze(0)).squeeze(0)
        elif self.cabecas_v5:
            pos_ids = torch.arange(len(spans), device=estados.device).clamp(max=self._POS_MAX)
            reunidos = self.contexto_spans((reunidos + self.emb_posicao_span(pos_ids)).unsqueeze(0)).squeeze(0)
        return reunidos

    def _calcular_logits_dependencia(self, reunidos: torch.Tensor) -> torch.Tensor:
        quantidade, dimensao = reunidos.shape
        if not quantidade:
            return reunidos.new_zeros((0, 0))

        dependente = reunidos.unsqueeze(1).expand(quantidade, quantidade, dimensao)
        prerequisito = reunidos.unsqueeze(0).expand(quantidade, quantidade, dimensao)
        if self.cabecas_v5:
            idx_i = torch.arange(quantidade, device=reunidos.device).unsqueeze(1).expand(quantidade, quantidade)
            idx_j = torch.arange(quantidade, device=reunidos.device).unsqueeze(0).expand(quantidade, quantidade)
            dist_ids = (idx_j - idx_i).clamp(-self._DIST_MAX, self._DIST_MAX) + self._DIST_MAX
            emb_dist = self.emb_distancia(dist_ids)
            pares_v5 = torch.cat(
                [dependente, prerequisito, dependente * prerequisito, (dependente - prerequisito).abs(), emb_dist],
                dim=-1,
            ).reshape(quantidade * quantidade, -1)
            logits_mlp = self.dependencia_v5(pares_v5)
        else:
            pares = torch.cat([dependente, prerequisito], dim=-1).reshape(quantidade * quantidade, 2 * dimensao)
            logits_mlp = self.dependencia(pares)

        dep_base = self.proj_dependente(reunidos)
        pre_base = self.proj_prerequisito(reunidos)
        if self.cabecas_v6:
            dep_base = self.norm_dependente(dep_base)
            pre_base = self.norm_prerequisito(pre_base)
        dep_proj = (
            dep_base.unsqueeze(1).expand(quantidade, quantidade, dimensao).reshape(quantidade * quantidade, dimensao)
        )
        pre_proj = (
            pre_base.unsqueeze(0).expand(quantidade, quantidade, dimensao).reshape(quantidade * quantidade, dimensao)
        )
        logits_bilinear = self.dependencia_bilinear(dep_proj, pre_proj)
        if self.cabecas_v6:
            logits_bilinear = logits_bilinear / math.sqrt(dimensao)

        dependencias = (logits_mlp + logits_bilinear).reshape(quantidade, quantidade)
        diagonal = torch.eye(quantidade, dtype=torch.bool, device=dependencias.device)
        return dependencias.masked_fill(diagonal, -1e9)

    def _aplicar_logit_norm(self, logits: torch.Tensor) -> torch.Tensor:
        if self.logit_norm_tau is None or logits.numel() == 0 or (self.logit_norm_apenas_treino and not self.training):
            return logits
        norma = torch.linalg.vector_norm(logits.float(), ord=2, dim=-1, keepdim=True).clamp(min=1e-7)
        return (logits.float() / (self.logit_norm_tau * norma)).to(dtype=logits.dtype)

    def prever_relacao_temporal(
        self,
        estados: torch.Tensor,
        span_data_ref: tuple[int, int] | None,
        spans: list[tuple[int, int]],
    ) -> torch.Tensor:
        """Cabeça auxiliar restrita ao treino para {passado, corrente, futuro, atemporal}."""
        if not self.cabecas_v7 or not spans or span_data_ref is None:
            return estados.new_zeros((len(spans), 4))
        dt_ini, dt_fim = span_data_ref
        if not (0 <= dt_ini < dt_fim <= estados.shape[0]):
            raise ValueError(f"span_data_ref inválido: {span_data_ref}")
        h_dt = estados[dt_ini:dt_fim].mean(dim=0)
        pares = []
        for inicio, fim in spans:
            if not (0 <= inicio < fim <= estados.shape[0]):
                raise ValueError(f"span inválido: {(inicio, fim)}")
            pares.append(torch.cat([h_dt, estados[inicio:fim].mean(dim=0)], dim=-1))
        return self.relacao_temporal(torch.stack(pares, dim=0))

    def prever_spans_e_embeddings(
        self, estados: torch.Tensor, spans: list[tuple[int, int]]
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Calcula logits de decisões/dependências e retorna também embeddings de spans."""
        reunidos = self._representar_spans(estados, spans)
        decisoes = self._aplicar_logit_norm(self.decisao(reunidos))
        dependencias = self._calcular_logits_dependencia(reunidos)
        return {"decisoes": decisoes, "dependencias": dependencias}, reunidos

    def prever_spans(self, estados: torch.Tensor, spans: list[tuple[int, int]]) -> dict[str, torch.Tensor]:
        """Calcula logits de decisões e dependências a partir dos estados de tokens."""
        saidas, _ = self.prever_spans_e_embeddings(estados, spans)
        return saidas

    def forward(self, input_ids, attention_mask, ordem_global, spans: list[tuple[int, int]]) -> dict:
        estados, bio = self.codificar_tokens(input_ids, attention_mask, ordem_global)
        saidas = self.prever_spans(estados, spans)
        return {"bio": bio, **saidas}
