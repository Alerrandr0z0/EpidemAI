"""Encoder compartilhado com cabeças de BIO, decisão e dependências."""

from __future__ import annotations

import torch
from torch import nn


class ModeloNLU(nn.Module):
    """Um encoder e três saídas: limites, decisões por span e arestas."""

    _POS_MAX = 15
    _DIST_MAX = 8

    def __init__(self, encoder: nn.Module, dimensao: int, *, cabecas_v5: bool = False):
        super().__init__()
        self.encoder = encoder
        self.cabecas_v5 = bool(cabecas_v5)
        self.bio = nn.Linear(dimensao, 3)
        self.decisao = nn.Linear(dimensao, 4)
        self.projecao_span = nn.Sequential(
            nn.Linear(3 * dimensao, dimensao),
            nn.GELU(),
            nn.LayerNorm(dimensao),
        )
        self.proj_dependente = nn.Linear(dimensao, dimensao)
        self.proj_prerequisito = nn.Linear(dimensao, dimensao)
        self.dependencia_bilinear = nn.Bilinear(dimensao, dimensao, 1, bias=False)
        if self.cabecas_v5:
            nhead = next(h for h in (8, 4, 2, 1) if dimensao % h == 0)
            dim_dist = max(4, dimensao // 4)
            self.emb_posicao_span = nn.Embedding(self._POS_MAX + 1, dimensao)
            camada = nn.TransformerEncoderLayer(
                d_model=dimensao,
                nhead=nhead,
                dim_feedforward=2 * dimensao,
                dropout=0.1,
                batch_first=True,
                norm_first=True,
            )
            self.contexto_spans = nn.TransformerEncoder(
                camada, num_layers=2, enable_nested_tensor=False,
            )
            self.emb_distancia = nn.Embedding(2 * self._DIST_MAX + 1, dim_dist)
            self.dependencia_v5 = nn.Sequential(
                nn.Linear(4 * dimensao + dim_dist, dimensao),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(dimensao, 1),
            )
        else:
            self.dependencia = nn.Sequential(
                nn.Linear(2 * dimensao, dimensao),
                nn.ReLU(),
                nn.Linear(dimensao, 1),
            )

    def codificar_tokens(self, input_ids, attention_mask, ordem_global) -> tuple[torch.Tensor, torch.Tensor]:
        """Executa o encoder uma vez e retorna (estados_ordenados, logits_bio)."""
        if input_ids.shape != ordem_global.shape or input_ids.shape != attention_mask.shape:
            raise ValueError("input_ids, attention_mask e ordem_global devem ter a mesma forma")

        ativos = (attention_mask != 0) | (ordem_global >= 0)
        if ativos.any() and input_ids.ndim == 2:
            comp_max = int(ativos.any(dim=0).nonzero(as_tuple=False)[-1].item()) + 1
            if comp_max < input_ids.shape[1]:
                input_ids = input_ids[:, :comp_max]
                attention_mask = attention_mask[:, :comp_max]
                ordem_global = ordem_global[:, :comp_max]

        saida = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        oculto = saida[0] if isinstance(saida, tuple) else saida.last_hidden_state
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
            estados = plano.new_zeros((n_tokens, dimensao)).index_copy(0, indices, plano[validos])
        else:
            estados = plano.new_zeros((0, dimensao))

        return estados, self.bio(estados)

    def prever_spans(self, estados: torch.Tensor, spans: list[tuple[int, int]]) -> dict[str, torch.Tensor]:
        """Calcula logits de decisões e dependências a partir dos estados de tokens."""
        n_tokens, dimensao = estados.shape
        for inicio, fim in spans:
            if not (0 <= inicio < fim <= n_tokens):
                raise ValueError(f"span inválido: {(inicio, fim)}")

        if spans:
            representacoes = []
            for inicio, fim in spans:
                h_inicio = estados[inicio]
                h_fim = estados[fim - 1]
                h_media = estados[inicio:fim].mean(dim=0)
                concatenado = torch.cat([h_inicio, h_fim, h_media], dim=-1)
                representacoes.append(h_media + self.projecao_span(concatenado))
            reunidos = torch.stack(representacoes)
            if self.cabecas_v5:
                pos_ids = torch.arange(len(spans), device=estados.device).clamp(max=self._POS_MAX)
                reunidos = self.contexto_spans((reunidos + self.emb_posicao_span(pos_ids)).unsqueeze(0)).squeeze(0)
        else:
            reunidos = estados.new_zeros((0, dimensao))
        decisoes = self.decisao(reunidos)

        quantidade = len(spans)
        if quantidade:
            dependente = reunidos.unsqueeze(1).expand(quantidade, quantidade, dimensao)
            prerequisito = reunidos.unsqueeze(0).expand(quantidade, quantidade, dimensao)
            if self.cabecas_v5:
                idx_i = torch.arange(quantidade, device=estados.device).unsqueeze(1).expand(quantidade, quantidade)
                idx_j = torch.arange(quantidade, device=estados.device).unsqueeze(0).expand(quantidade, quantidade)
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

            dep_proj = (
                self.proj_dependente(reunidos)
                .unsqueeze(1)
                .expand(quantidade, quantidade, dimensao)
                .reshape(quantidade * quantidade, dimensao)
            )
            pre_proj = (
                self.proj_prerequisito(reunidos)
                .unsqueeze(0)
                .expand(quantidade, quantidade, dimensao)
                .reshape(quantidade * quantidade, dimensao)
            )
            logits_bilinear = self.dependencia_bilinear(dep_proj, pre_proj)

            dependencias = (logits_mlp + logits_bilinear).reshape(quantidade, quantidade)
            diagonal = torch.eye(quantidade, dtype=torch.bool, device=dependencias.device)
            dependencias = dependencias.masked_fill(diagonal, -1e9)
        else:
            dependencias = estados.new_zeros((0, 0))

        return {"decisoes": decisoes, "dependencias": dependencias}

    def forward(self, input_ids, attention_mask, ordem_global, spans: list[tuple[int, int]]) -> dict:
        estados, bio = self.codificar_tokens(input_ids, attention_mask, ordem_global)
        saidas = self.prever_spans(estados, spans)
        return {"bio": bio, **saidas}
