"""Testes unitários da evolução v5.1 (Mahalanobis OOD, LogitNorm apenas treino, Group DRO, R-Drop, dataset e pipeline)."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from epidemai.aplicacao.roteador_nlu import RoteadorHibridoNLU
from epidemai.nlu.contrato_nlu_unificado import (
    AnotacaoNLU,
    ComponenteNLU,
    EntradaNLU,
    Trecho,
)
from epidemai.nlu.decodificacao_nlu import (
    LimiaresNLU,
    PoliticaSeletivaNLU,
    aplicar_politica_seletiva,
    calcular_distancia_mahalanobis,
    extrair_embedding_pergunta,
)
from epidemai.nlu.inferencia_nlu import inferir_preparado
from epidemai.nlu.modelo_nlu import ModeloNLU
from epidemai.nlu.runtime_numpy import MotorNLUNumPy
from epidemai.nlu.tokens_nlu import preparar_entrada
from experiments.dataset_analitico.ciclo_nlu import _ajustar_mahalanobis_ood
from experiments.dataset_analitico.treinar_nlu_cli import validar_config
from experiments.dataset_analitico.treino_nlu import (
    _atualizar_pesos_group_dro,
    _grupo_dro_macro,
    montar_exemplo,
    treinar_epoca_nlu,
)
from test_tokens_nlu import TokenizerFalso


class _EncoderFalsoOOD(nn.Module):
    def __init__(self, dimensao: int = 16) -> None:
        super().__init__()
        self.embedding = nn.Embedding(4096, dimensao)
        self.proj = nn.Linear(dimensao, dimensao)
        self.config = SimpleNamespace(hidden_size=dimensao)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h = self.proj(self.embedding(input_ids))
        return (h * attention_mask.unsqueeze(-1),)


def test_logit_norm_apenas_treino_e_paridade_numpy() -> None:
    torch.manual_seed(11)
    enc = _EncoderFalsoOOD(dimensao=16)
    modelo = ModeloNLU(
        enc,
        dimensao=16,
        cabecas_v7=True,
        versao_contrato="2.0.0",
        logit_norm_tau=0.04,
        logit_norm_apenas_treino=True,
    )
    estados = torch.randn((8, 16), dtype=torch.float32)
    spans = [(0, 3), (4, 8)]

    modelo.train()
    out_train = modelo.prever_spans(estados, spans)
    normas_train = torch.linalg.vector_norm(out_train["decisoes"], ord=2, dim=-1)
    assert torch.allclose(normas_train, torch.full_like(normas_train, 1.0 / 0.04), atol=1e-4)

    modelo.eval()
    with torch.no_grad():
        out_eval, emb_eval = modelo.prever_spans_e_embeddings(estados, spans)
    normas_eval = torch.linalg.vector_norm(out_eval["decisoes"], ord=2, dim=-1)
    assert not torch.allclose(normas_eval, torch.full_like(normas_eval, 1.0 / 0.04), atol=1e-2)

    heads_exportadas = {
        k: v.detach().cpu().numpy()
        for k, v in modelo.state_dict().items()
        if not k.startswith(("encoder.", "relacao_temporal."))
    }
    motor = MotorNLUNumPy(
        infer_request=SimpleNamespace(infer=lambda x: {}),
        tokenizer=SimpleNamespace(),
        pesos_heads=heads_exportadas,
        id_inicio=101,
        id_fim=102,
        id_pad=0,
        cabecas_v5=True,
        cabecas_v6=True,
        cabecas_v7=True,
        usar_crf=True,
        versao_contrato="2.0.0",
        logit_norm_tau=0.04,
        logit_norm_apenas_treino=True,
    )
    out_np, emb_np = motor.prever_spans_e_embeddings(estados.numpy(), spans)
    assert np.allclose(emb_np, emb_eval.numpy(), atol=1e-4)
    assert np.allclose(out_np["decisoes"], out_eval["decisoes"].numpy(), atol=1e-4)
    assert np.allclose(out_np["dependencias"], out_eval["dependencias"].numpy(), atol=1e-4)


def test_mahalanobis_ood_extracao_politica_e_roteador() -> None:
    tok = TokenizerFalso()
    ent = EntradaNLU(pergunta="Casos de dengue em Natal", historico=["Ano 2024"])
    tokens = preparar_entrada(ent, tok, limite=32, orcamento_tokens=64, data_referencia="2026-06-01")
    mapa = [m for b in tokens["mapa_tokens"] for m in b if m is not None]
    estados = np.zeros((len(mapa), 4), dtype=np.float32)
    for item in mapa:
        if item["fonte"] == "pergunta":
            estados[item["global"]] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        else:
            estados[item["global"]] = np.array([-50.0, -50.0, -50.0, -50.0], dtype=np.float32)

    emb_q = extrair_embedding_pergunta(estados, tokens)
    assert emb_q is not None
    assert np.allclose(emb_q, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32), atol=1e-5)

    stats = {
        "medias": np.array([[1.0, 2.0, 3.0, 4.0], [10.0, 10.0, 10.0, 10.0]], dtype=np.float32),
        "precisao": np.eye(4, dtype=np.float32) * 2.0,
    }
    assert calcular_distancia_mahalanobis(emb_q, stats) == pytest.approx(0.0, abs=1e-6)
    dist_ood = calcular_distancia_mahalanobis(np.array([4.0, 6.0, 3.0, 4.0], dtype=np.float32), stats)
    assert dist_ood == pytest.approx(math.sqrt(2.0 * (9.0 + 16.0)), rel=1e-5)

    anot = AnotacaoNLU(
        versao="2.0.0",
        id="t1",
        familia_id="f1",
        entrada=ent,
        componentes=[
            ComponenteNLU(
                id="c0",
                trecho=Trecho(fonte="pergunta", inicio=0, fim=len(ent.pergunta), texto=ent.pergunta),
                decisao="executar",
                depende_de=[],
            )
        ],
        esclarecimento=None,
    )
    pol = PoliticaSeletivaNLU(limiar_confianca=0.4, max_componentes_aceitos=4, tau_mahalanobis=3.0)
    _, meta_id = aplicar_politica_seletiva(
        anot, confianca_cadeia=0.95, politica=pol, distancia_mahalanobis=1.5
    )
    assert meta_id["aceito_seletivo"] is True
    assert meta_id["distancia_mahalanobis"] == pytest.approx(1.5)

    ajustada_ood, meta_ood = aplicar_politica_seletiva(
        anot, confianca_cadeia=0.95, politica=pol, distancia_mahalanobis=4.2
    )
    assert meta_ood["aceito_seletivo"] is False
    assert meta_ood["motivo_roteamento"] == "mahalanobis_ood"
    assert ajustada_ood.componentes[0].decisao == "clarificar"

    roteador = RoteadorHibridoNLU(
        lambda: SimpleNamespace(predizer=lambda p, h: SimpleNamespace(anotacao=ajustada_ood, confianca=0.95, seletiva=meta_ood)),
    )
    dec = roteador.decidir(ent.pergunta, [])
    assert dec.modo == "resposta_direta"
    assert dec.resposta_direta is not None
    assert dec.resposta_direta["motivo"] == "nlu_ood_mahalanobis"

    # Também extrai embedding_pergunta via inferir_preparado
    modelo = ModeloNLU(_EncoderFalsoOOD(dimensao=16), dimensao=16, cabecas_v7=True, versao_contrato="2.0.0")
    limiares = LimiaresNLU(bio=0.01, decisao=0.01, dependencia=0.5, margem_dependencia=0.0)
    _, saidas, _ = inferir_preparado(modelo, ent, tokens, limiares, incluir_embedding_pergunta=True)
    assert saidas is not None and "embedding_pergunta" in saidas
    assert saidas["embedding_pergunta"].shape == (16,)


def test_group_dro_positivos_rdrop_reuso_e_mahalanobis_weights_only(tmp_path) -> None:
    class _ContadorEncoder(nn.Module):
        def __init__(self, dimensao: int = 16) -> None:
            super().__init__()
            self.embedding = nn.Embedding(4096, dimensao)
            self.proj = nn.Linear(dimensao, dimensao)
            self.config = SimpleNamespace(hidden_size=dimensao)
            self.chamadas = 0

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
            self.chamadas += 1
            h = self.proj(self.embedding(input_ids))
            return (h * attention_mask.unsqueeze(-1),)

    tok = TokenizerFalso()
    exemplos = []
    for idx, (txt, dec) in enumerate(
        [
            ("Casos de dengue 2024", "executar"),
            ("Receita de bolo caseiro", "fora_escopo"),
            ("Guia de vigilancia SRAG", "documental"),
            ("Dados particulares da mae", "nao_respondível"),
        ]
    ):
        anot = AnotacaoNLU(
            versao="2.0.0",
            id=f"ex_{idx}",
            familia_id=f"fam_{idx}",
            entrada=EntradaNLU(pergunta=txt, historico=[]),
            componentes=[
                ComponenteNLU(
                    id="c0",
                    trecho=Trecho(fonte="pergunta", inicio=0, fim=len(txt), texto=txt),
                    decisao=dec,  # type: ignore[arg-type]
                    depende_de=[],
                )
            ],
            esclarecimento=None,
        )
        exemplos.append(montar_exemplo(anot, tok, limite=32, orcamento_tokens=64))

    assert _grupo_dro_macro(exemplos[0]) == "1c:executar"
    estado_dro = {"1c:executar": 0.5, "1c:fora_escopo": 0.5}
    pesos = _atualizar_pesos_group_dro(exemplos[:2], [0.01, 25.0], estado_dro, 0.2)
    assert all(p > 0.0 for p in pesos)
    assert sum(estado_dro.values()) == pytest.approx(1.0, abs=1e-6)
    assert estado_dro["1c:fora_escopo"] > estado_dro["1c:executar"]

    enc = _ContadorEncoder(dimensao=16)
    modelo = ModeloNLU(enc, dimensao=16, cabecas_v7=True, versao_contrato="2.0.0")
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-3)
    loss_ep = treinar_epoca_nlu(
        modelo,
        exemplos,
        opt,
        tamanho_lote=2,
        rdrop_alpha=0.25,
        group_dro_eta=0.05,
        estado_group_dro=estado_dro,
    )
    assert math.isfinite(loss_ep)
    # 4 exemplos em tamanho_lote=2 => 2 chamadas do encoder (R-Drop reutiliza estados sem rechamar encoder)
    assert enc.chamadas == 2

    mah = _ajustar_mahalanobis_ood(modelo, exemplos, shrinkage=0.05, tamanho_lote=2)
    assert mah is not None
    assert mah["medias"].shape == (4, 16)
    assert mah["precisao"].shape == (16, 16)
    ckpt_p = tmp_path / "ckpt_mah.pt"
    torch.save({"modelo": modelo.state_dict(), "mahalanobis_ood": mah}, ckpt_p)
    recarregado = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    assert "mahalanobis_ood" in recarregado
    assert torch.allclose(recarregado["mahalanobis_ood"]["medias"], mah["medias"])

    validar_config(
        {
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
            "candidatos_limiares": [{"bio": 0.5, "decisao": 0.45, "dependencia": 0.5, "margem_dependencia": 0.0}],
            "group_dro_eta": 0.01,
            "rdrop_alpha": 0.25,
            "logit_norm_apenas_treino": True,
            "usar_mahalanobis_ood": True,
        }
    )


def test_dados_etapa5_v5_1_matriz_3x3_mcd_e_poda_atalhos() -> None:
    dados_dir = Path(__file__).resolve().parents[1] / "experiments" / "nlu_caminho_b" / "dados_etapa5_v5_1"
    if not dados_dir.is_dir():
        pytest.skip("dados_etapa5_v5_1 ausente")

    rel = json.loads((dados_dir / "relatorio_generalizacao_v5_1.json").read_text(encoding="utf-8"))
    assert rel["atalhos"]["n_atalhos_criticos"] <= 220

    for nome in ("dev_b_vs_treino", "dev_b_vs_dev_calibracao", "dev_b_vs_dev_epoca"):
        mcd = rel["mcd_disjuncao"][nome]
        assert mcd["exQ"] == 0
        assert mcd["exC"] == 0
        assert mcd["exEsqC"] == 0
        assert mcd["seqC_ge_limiar"] == 0
    assert all(v == 0 for v in rel["mcd_disjuncao"]["colisoes_externas"].values())

    for split_nome, esperado_min in (("treino_caminho_b.jsonl", 90), ("dev_epoca.jsonl", 6), ("dev_calibracao.jsonl", 8), ("dev_transferencia_b.jsonl", 10)):
        linhas = [json.loads(ln) for ln in (dados_dir / split_nome).read_text(encoding="utf-8").splitlines() if ln.strip()]
        cf_fams = Counter(
            x["familia_id"]
            for x in linhas
            if "cf_dataref_" in x["familia_id"]
        )
        assert len(cf_fams) == 9, f"{split_nome}: esperado 9 celulas CF, obtido {len(cf_fams)}"
        assert min(cf_fams.values()) >= esperado_min, f"{split_nome}: {cf_fams}"
