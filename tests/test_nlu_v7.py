"""Testes unitários e de integração da evolução definitiva v7.0 (SupCon, AFR, Mahalanobis multi-subcentroide e CDA)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from epidemai.nlu.contrato_nlu_unificado import (
    AnotacaoNLU,
    ComponenteNLU,
    EntradaNLU,
    Trecho,
)
from epidemai.nlu.decodificacao_nlu import (
    LimiaresNLU,
    calcular_distancia_mahalanobis,
    extrair_embedding_pergunta,
)
from epidemai.nlu.modelo_nlu import ModeloNLU
from experiments.dataset_analitico.ciclo_nlu import (
    _ajustar_mahalanobis_ood,
    _kmeans_deterministico,
    _reponderar_ultima_camada_dfr,
)
from experiments.dataset_analitico.treinar_nlu_cli import validar_config
from experiments.dataset_analitico.treino_nlu import (
    _perda_supcon_spans,
    montar_exemplo,
    treinar_epoca_nlu,
)
from test_tokens_nlu import TokenizerFalso


class _EncV7(nn.Module):
    def __init__(self, dimensao: int = 8) -> None:
        super().__init__()
        self.embedding = nn.Embedding(4096, dimensao)
        self.proj = nn.Linear(dimensao, dimensao)
        self.config = SimpleNamespace(hidden_size=dimensao)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h = self.proj(self.embedding(input_ids))
        return (h * attention_mask.unsqueeze(-1),)


def _anot(uid: str, texto: str, decisao: str) -> AnotacaoNLU:
    return AnotacaoNLU(
        versao="2.0.0",
        id=uid,
        familia_id=f"fam_{uid}",
        entrada=EntradaNLU(pergunta=texto, historico=[]),
        componentes=[
            ComponenteNLU(
                id="c0",
                trecho=Trecho(fonte="pergunta", inicio=0, fim=len(texto), texto=texto),
                decisao=decisao,  # type: ignore[arg-type]
                depende_de=[],
            )
        ],
        esclarecimento=None,
    )


def test_supcon_spans_separa_clusters_e_integra_treino() -> None:
    embs_separados = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.98, 0.02, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.02, 0.98, 0.0, 0.0]],
        dtype=torch.float32,
    )
    embs_misturados = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.98, 0.02, 0.0, 0.0], [0.02, 0.98, 0.0, 0.0]],
        dtype=torch.float32,
    )
    alvos = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    perda_sep = float(_perda_supcon_spans(embs_separados, alvos, temperatura=0.15).item())
    perda_mist = float(_perda_supcon_spans(embs_misturados, alvos, temperatura=0.15).item())
    assert math.isfinite(perda_sep) and math.isfinite(perda_mist)
    assert perda_sep < perda_mist

    tok = TokenizerFalso()
    exemplos = [
        montar_exemplo(_anot("s1", "casos dengue 2024", "executar"), tok, limite=32, orcamento_tokens=64),
        montar_exemplo(_anot("s2", "obitos zika 2023", "executar"), tok, limite=32, orcamento_tokens=64),
        montar_exemplo(_anot("s3", "receita bolo chocolate", "fora_escopo"), tok, limite=32, orcamento_tokens=64),
        montar_exemplo(_anot("s4", "trocar senha computador", "fora_escopo"), tok, limite=32, orcamento_tokens=64),
    ]
    torch.manual_seed(3)
    modelo = ModeloNLU(_EncV7(8), dimensao=8, cabecas_v7=True, versao_contrato="2.0.0")
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-3)
    loss_ep = treinar_epoca_nlu(
        modelo, exemplos, opt, tamanho_lote=4, supcon_alpha=0.15, supcon_temperatura=0.15
    )
    assert math.isfinite(loss_ep) and loss_ep > 0.0


def test_mahalanobis_multi_subcentroide_e_afr_automatico() -> None:
    torch.manual_seed(17)
    vetores = torch.cat(
        [
            torch.randn(12, 6, dtype=torch.float64) * 0.05 + torch.tensor([5.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            torch.randn(12, 6, dtype=torch.float64) * 0.05 + torch.tensor([-5.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ],
        dim=0,
    )
    c1, a1 = _kmeans_deterministico(vetores, 2)
    c2, a2 = _kmeans_deterministico(vetores, 2)
    assert torch.allclose(c1, c2) and torch.equal(a1, a2)
    assert c1.shape == (2, 6)

    tok = TokenizerFalso()
    exemplos = [
        montar_exemplo(_anot(f"fe_a_{i}", f"senha sistema servidor {i}", "fora_escopo"), tok, limite=32, orcamento_tokens=64)
        for i in range(6)
    ] + [
        montar_exemplo(_anot(f"fe_b_{i}", f"receita bolo farinha {i}", "fora_escopo"), tok, limite=32, orcamento_tokens=64)
        for i in range(6)
    ] + [
        montar_exemplo(_anot(f"ex_{i}", f"casos dengue natal {2020 + i}", "executar"), tok, limite=32, orcamento_tokens=64)
        for i in range(4)
    ]
    modelo = ModeloNLU(_EncV7(8), dimensao=8, cabecas_v7=True, versao_contrato="2.0.0")
    mah_unico = _ajustar_mahalanobis_ood(modelo, exemplos, tamanho_lote=4)
    mah_multi = _ajustar_mahalanobis_ood(
        modelo, exemplos, tamanho_lote=4, subcentroides_por_classe={"fora_escopo": 2}
    )
    assert mah_unico is not None and mah_multi is not None
    assert mah_unico["medias"].shape == (2, 8)
    assert mah_multi["medias"].shape == (3, 8)
    assert mah_multi["precisao"].shape == (8, 8)

    modelo.eval()
    with torch.no_grad():
        est, _ = modelo.codificar_tokens(
            input_ids=exemplos[0]["tokens"]["input_ids"],
            attention_mask=exemplos[0]["tokens"]["attention_mask"],
            ordem_global=exemplos[0]["tokens"]["ordem_global"],
        )
    emb = extrair_embedding_pergunta(est, exemplos[0]["tokens"])
    d_m = calcular_distancia_mahalanobis(emb, {k: v.numpy() for k, v in mah_multi.items()})
    assert d_m is not None and math.isfinite(d_m)

    # AFR automático com busca em grade (gamma, l2) + gate fail-safe
    with torch.no_grad():
        modelo.bio.weight.zero_()
        modelo.bio.bias.copy_(torch.tensor([-4.0, 1.0, 3.0]))
        modelo.decisao.weight.zero_()
        modelo.decisao.bias.copy_(torch.tensor([0.5, -0.3, -0.3, -0.3, -0.3]))
    lim = LimiaresNLU(bio=0.01, decisao=0.01, dependencia=0.5, margem_dependencia=0.0)
    res_afr = _reponderar_ultima_camada_dfr(
        modelo,
        exemplos,
        dev_alvo=exemplos,
        limiar_ref=lim,
        kwargs_dev={"pesos_perda": {"bio": 1.0, "decisao": 1.0, "dependencia": 1.0}},
        epocas=3,
        l2=0.05,
        tamanho_lote=4,
        semente=42,
    )
    assert res_afr["executado"] is True
    assert res_afr["modo"] == "afr"
    assert res_afr["aceito"] is True
    assert res_afr["melhor_gamma"] in (0.5, 1.0, 2.0)

    cfg_base = {
        "modelo": "Itau-Unibanco/NorBERTo-base",
        "revisao": "a" * 40,
        "epocas": 1,
        "taxa": 1e-4,
        "acumulacao": 1,
        "limite": 64,
        "orcamento_tokens": 128,
        "semente": 42,
        "versao_contrato": "2.0.0",
        "classes_decisao": ["executar", "clarificar", "fora_escopo", "nao_respondível", "documental"],
        "candidatos_limiares": [{"bio": 0.5, "decisao": 0.35, "dependencia": 0.5, "margem_dependencia": 0.0}],
        "supcon_alpha": 0.1,
        "supcon_temperatura": 0.15,
        "mahalanobis_subcentroides": {"fora_escopo": 4, "nao_respondível": 3},
    }
    validar_config(cfg_base)
    with pytest.raises(ValueError, match="supcon_temperatura"):
        validar_config({**cfg_base, "supcon_temperatura": 0.0})
    with pytest.raises(ValueError, match="mahalanobis_subcentroides"):
        validar_config({**cfg_base, "mahalanobis_subcentroides": {"fora_escopo": 0}})
