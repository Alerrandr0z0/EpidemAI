"""Testes unitários e de paridade da Fase 2 (cabecas_v7, dígitos, SOTA losses, Deep k-NN e telemetria)."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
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
    decisoes_para_versao,
    intervalos_digitos_datas,
)
from epidemai.nlu.decodificacao_nlu import (
    LimiaresNLU,
    PoliticaSeletivaNLU,
    aplicar_politica_seletiva,
    calcular_confianca_saidas,
    calcular_distancia_knn,
)
from epidemai.nlu.modelo_nlu import ModeloNLU
from epidemai.nlu.runtime_numpy import MotorNLUNumPy, preparar_entrada_rust
from epidemai.nlu.servico import (
    ServicoNLU,
    _detectar_flags_arquitetura,
    _mesclar_config_artefato,
)
from epidemai.nlu.tokens_nlu import preparar_entrada
from experiments.dataset_analitico import ciclo_nlu
from experiments.dataset_analitico.treinar_nlu_cli import (
    CAMPOS_CONFIG_OPCIONAIS,
    validar_config,
)
from experiments.dataset_analitico.treino_nlu import (
    _extrair_contexto_temporal,
    montar_exemplo,
    perda_multitarefa,
    treinar_epoca_nlu,
)
from test_tokens_nlu import TokenizerFalso


class _TokAnosAssimetrico:
    """Simula BPE assimétrico: 2024 é 1 token, 2026 vira '20'+'26'."""

    is_fast = True
    cls_token_id = 101
    sep_token_id = 102
    pad_token_id = 0

    def _tokens_e_offsets(self, texto: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        for m in re.finditer(r"\w+|[^\w\s]", texto, flags=re.UNICODE):
            tok = m.group()
            ini, fim = m.start(), m.end()
            if tok == "2026":
                ids.extend([2020, 2026])
                offsets.extend([(ini, ini + 2), (ini + 2, fim)])
            elif tok == "2024":
                ids.append(9024)
                offsets.append((ini, fim))
            elif len(tok) == 1 and tok.isdigit():
                ids.append(100 + int(tok))
                offsets.append((ini, fim))
            else:
                ids.append(sum(ord(c) for c in tok) % 900 + 200)
                offsets.append((ini, fim))
        return ids, offsets

    def __call__(
        self,
        texto: str,
        *,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
        truncation: bool = False,
    ) -> dict:
        assert add_special_tokens is False and return_offsets_mapping is True and truncation is False
        ids, offsets = self._tokens_e_offsets(texto)
        return {"input_ids": ids, "offset_mapping": offsets}

    def encode(self, texto: str, add_special_tokens: bool = False):
        assert add_special_tokens is False
        ids, offsets = self._tokens_e_offsets(texto)
        return SimpleNamespace(ids=ids, offsets=offsets)

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        return 2


class _EncLinear(nn.Module):
    def __init__(self, dimensao: int = 16) -> None:
        super().__init__()
        self.embedding = nn.Embedding(4096, dimensao)
        self.proj = nn.Linear(dimensao, dimensao)
        self.config = SimpleNamespace(hidden_size=dimensao)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h = self.proj(self.embedding(input_ids))
        return (h * attention_mask.unsqueeze(-1),)


def test_quebra_simetrica_digitos_datas_offsets_e_paridade_rust() -> None:
    tok = _TokAnosAssimetrico()
    e24 = EntradaNLU(pergunta="Casos em 2024 e 10/08/2026?", historico=[])
    e26 = EntradaNLU(pergunta="Casos em 2026 e 10/08/2026?", historico=[])

    # Default preserva comportamento legado assimétrico
    leg24 = preparar_entrada(e24, tok, limite=32, orcamento_tokens=128, data_referencia="2024-12-07")
    leg26 = preparar_entrada(e26, tok, limite=32, orcamento_tokens=128, data_referencia="2026-12-07")
    assert 9024 in leg24["input_ids"][0].tolist()
    assert 2020 in leg26["input_ids"][0].tolist()

    # Com flag ativa, anos e datas viram tokens unitários com offsets exatos (i, i+1)
    pt24 = preparar_entrada(
        e24, tok, limite=64, orcamento_tokens=128, data_referencia="2024-12-07", quebrar_digitos_datas=True
    )
    pt26 = preparar_entrada(
        e26, tok, limite=64, orcamento_tokens=128, data_referencia="2026-12-07", quebrar_digitos_datas=True
    )
    rs26 = preparar_entrada_rust(
        e26, tok, id_inicio=101, id_fim=102, id_pad=0,
        limite=64, orcamento_tokens=128, data_referencia="2026-12-07", quebrar_digitos_datas=True,
    )
    assert pt26["input_ids"].numpy().tolist() == rs26["input_ids"].tolist()
    assert pt26["ordem_global"].numpy().tolist() == rs26["ordem_global"].tolist()

    mapa24 = [m for b in pt24["mapa_tokens"] for m in b if m is not None]
    mapa26 = [m for b in pt26["mapa_tokens"] for m in b if m is not None]
    assert len(mapa24) == len(mapa26)

    q_items26 = [m for m in mapa26 if m["fonte"] == "pergunta"]
    for m in q_items26:
        assert e26.pergunta[m["inicio"]:m["fim"]] == m["texto"]
    digitos_2026 = [m for m in q_items26 if m["inicio"] >= 9 and m["fim"] <= 13]
    assert [(m["texto"], m["inicio"], m["fim"]) for m in digitos_2026] == [
        ("2", 9, 10), ("0", 10, 11), ("2", 11, 12), ("6", 12, 13)
    ]

    # Números comuns fora de anos/datas (ex.: "1500") permanecem intactos
    assert intervalos_digitos_datas("1500 casos em 2025 e 2026-01-02") == [
        (14, 18), (21, 25), (26, 28), (29, 31)
    ]

    # montar_exemplo alinha span contendo ano quebrado em 4 tokens
    anot = AnotacaoNLU(
        versao="2.0.0",
        id="dt1",
        familia_id="fdt1",
        entrada=e26,
        componentes=[
            ComponenteNLU(
                id="c0",
                trecho=Trecho(fonte="pergunta", inicio=0, fim=13, texto="Casos em 2026"),
                decisao="executar",
                depende_de=[],
            )
        ],
        esclarecimento=None,
    )
    ex = montar_exemplo(
        anot, tok, limite=64, orcamento_tokens=128, data_referencia="2026-12-07", quebrar_digitos_datas=True
    )
    g_ini = next(m["global"] for m in mapa26 if m["fonte"] == "pergunta" and m["inicio"] == 0)
    g_fim = next(m["global"] for m in mapa26 if m["fonte"] == "pergunta" and m["fim"] == 13) + 1
    assert ex["spans"] == [(g_ini, g_fim)]


def test_cabecas_v7_gap_direito_logit_norm_e_paridade_numpy() -> None:
    torch.manual_seed(42)
    enc = _EncLinear(dimensao=16)
    modelo = ModeloNLU(
        enc,
        dimensao=16,
        cabecas_v7=True,
        versao_contrato="2.0.0",
        logit_norm_tau=0.05,
    )
    assert modelo.cabecas_v7 is True and modelo.cabecas_v6 is True and modelo.cabecas_v5 is True
    assert not hasattr(modelo, "emb_posicao_span")
    assert hasattr(modelo, "attn_span_nucleo") and hasattr(modelo, "emb_sem_gap_dir")
    assert hasattr(modelo, "relacao_temporal")
    assert len(modelo.contexto_spans.layers) == 2

    # Autodetecção de arquitetura preserva v6=False para v7 e v7=True pela presença de attn_span_nucleo.weight
    estado = modelo.state_dict()
    assert _detectar_flags_arquitetura({}, estado) == (True, True, True, True)
    modelo_v6 = ModeloNLU(_EncLinear(dimensao=16), dimensao=16, cabecas_v6=True, versao_contrato="2.0.0")
    assert _detectar_flags_arquitetura({}, modelo_v6.state_dict()) == (True, True, False, True)

    modelo.eval()
    tok = TokenizerFalso()
    e_a = preparar_entrada(EntradaNLU(pergunta="um dois ponteA quatro cinco", historico=[]), tok, limite=16, orcamento_tokens=64)
    e_b = preparar_entrada(EntradaNLU(pergunta="um dois ponteB quatro cinco", historico=[]), tok, limite=16, orcamento_tokens=64)
    chaves = ("input_ids", "attention_mask", "ordem_global")

    # Gap direito de c0 (0, 2) muda decisão/dependência via _vetor_gap_direito
    out_a = modelo(**{k: e_a[k] for k in chaves}, spans=[(0, 2), (3, 5)])
    out_b = modelo(**{k: e_b[k] for k in chaves}, spans=[(0, 2), (3, 5)])
    assert not torch.allclose(out_a["decisoes"], out_b["decisoes"])
    assert not torch.allclose(out_a["dependencias"], out_b["dependencias"])

    # LogitNorm no forward garante norma L2 constante == 1 / logit_norm_tau
    normas = torch.linalg.vector_norm(out_a["decisoes"], ord=2, dim=-1)
    assert torch.allclose(normas, torch.full_like(normas, 1.0 / 0.05), atol=1e-4)

    # Paridade estrita PyTorch FP32 == MotorNLUNumPy (excluindo relacao_temporal como no norberto_heads.safetensors)
    heads_exportadas = {
        k: v.detach().cpu().numpy()
        for k, v in estado.items()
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
        logit_norm_tau=0.05,
    )
    estados_t = torch.randn((10, 16), dtype=torch.float32)
    spans = [(0, 3), (4, 7), (8, 10)]
    with torch.no_grad():
        bio_t = modelo._emitir_bio(estados_t).numpy()
        saidas_t, emb_t = modelo.prever_spans_e_embeddings(estados_t, spans)
    bio_np = motor._emitir_bio(estados_t.numpy())
    saidas_np, emb_np = motor.prever_spans_e_embeddings(estados_t.numpy(), spans)

    assert np.allclose(bio_np, bio_t, atol=1e-4)
    assert np.allclose(emb_np, emb_t.numpy(), atol=1e-4)
    assert np.allclose(saidas_np["decisoes"], saidas_t["decisoes"].numpy(), atol=1e-4)
    assert np.allclose(saidas_np["dependencias"], saidas_t["dependencias"].numpy(), atol=1e-4)


def test_focal_loss_vrex_e_relacao_temporal_no_treino() -> None:
    torch.manual_seed(7)
    enc = _EncLinear(dimensao=16)
    modelo = ModeloNLU(
        enc,
        dimensao=16,
        cabecas_v7=True,
        versao_contrato="2.0.0",
        logit_norm_tau=0.04,
    )
    tok = _TokAnosAssimetrico()

    anot_passado = AnotacaoNLU(
        versao="2.0.0",
        id="t_pas",
        familia_id="f_pas",
        entrada=EntradaNLU(pergunta="Casos de dengue em 2024 e óbitos", historico=[]),
        componentes=[
            ComponenteNLU(id="c0", trecho=Trecho(fonte="pergunta", inicio=0, fim=23, texto="Casos de dengue em 2024"), decisao="executar", depende_de=[]),
            ComponenteNLU(id="c1", trecho=Trecho(fonte="pergunta", inicio=26, fim=32, texto="óbitos"), decisao="executar", depende_de=["c0"]),
        ],
        esclarecimento=None,
    )
    anot_futuro = AnotacaoNLU(
        versao="2.0.0",
        id="t_fut",
        familia_id="f_fut",
        entrada=EntradaNLU(pergunta="Casos em 2028?", historico=[]),
        componentes=[
            ComponenteNLU(id="c0", trecho=Trecho(fonte="pergunta", inicio=0, fim=13, texto="Casos em 2028"), decisao="nao_respondível", depende_de=[]),
        ],
        esclarecimento=None,
    )
    ex_pas = montar_exemplo(
        anot_passado, tok, limite=64, orcamento_tokens=128, data_referencia="2026-12-07", quebrar_digitos_datas=True
    )
    ex_fut = montar_exemplo(
        anot_futuro, tok, limite=64, orcamento_tokens=128, data_referencia="2026-12-07", quebrar_digitos_datas=True
    )

    span_dt, alvos_pas = _extrair_contexto_temporal(ex_pas)
    assert span_dt is not None and span_dt[0] == 0
    assert alvos_pas.tolist() == [0, 3]  # passado, atemporal
    _, alvos_fut = _extrair_contexto_temporal(ex_fut)
    assert alvos_fut.tolist() == [2]  # futuro

    # Focal loss funciona e difere de BCE padrão
    saidas_p = {"bio": torch.zeros((4, 3)), "decisoes": torch.zeros((2, 5)), "dependencias": torch.tensor([[-1e9, -2.0], [2.0, -1e9]])}
    alvos_p = {"bio": torch.zeros((4,), dtype=torch.long), "decisoes": torch.zeros((2,), dtype=torch.long), "dependencias": torch.tensor([[0.0, 0.0], [1.0, 0.0]])}
    l_bce = perda_multitarefa(saidas_p, alvos_p, versao_contrato="2.0.0")
    l_focal = perda_multitarefa(saidas_p, alvos_p, versao_contrato="2.0.0", focal_gamma_dep=2.0, focal_alpha_dep=0.75)
    assert float(l_focal) != pytest.approx(float(l_bce))

    # Época conjunta com Focal + V-REx + relacao_temporal atualiza pesos incluindo relacao_temporal
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-3)
    antes_temp = modelo.relacao_temporal.weight.detach().clone()
    loss_ep = treinar_epoca_nlu(
        modelo,
        [ex_pas, ex_fut],
        opt,
        tamanho_lote=2,
        focal_gamma_dep=2.0,
        focal_alpha_dep=0.7,
        vrex_beta=1.0,
        peso_relacao_temporal=0.3,
    )
    assert np.isfinite(loss_ep) and loss_ep > 0.0
    assert not torch.equal(antes_temp, modelo.relacao_temporal.weight.detach())


def test_cli_campos_v7_e_calibracao_canonica_knn_bank(tmp_path: Path, monkeypatch) -> None:
    esperados = {
        "cabecas_v7", "quebrar_digitos_datas", "logit_norm_tau",
        "focal_gamma_dep", "focal_alpha_dep", "vrex_beta",
        "peso_relacao_temporal", "knn_bank_tamanho", "knn_k",
    }
    assert esperados <= CAMPOS_CONFIG_OPCIONAIS
    cfg_base = {
        "modelo": "Itau-Unibanco/NorBERTo-base",
        "revisao": "a" * 40,
        "epocas": 1,
        "taxa": 1e-4,
        "acumulacao": 1,
        "limite": 64,
        "orcamento_tokens": 128,
        "semente": 42,
        "candidatos_limiares": [{"bio": 0.5, "decisao": 0.5, "dependencia": 0.5, "margem_dependencia": 0.0}],
        "cabecas_v7": True,
        "quebrar_digitos_datas": True,
        "logit_norm_tau": 0.04,
        "focal_gamma_dep": 2.0,
        "focal_alpha_dep": 0.7,
        "vrex_beta": 1.0,
        "peso_relacao_temporal": 0.3,
        "knn_bank_tamanho": 64,
        "knn_k": 5,
        "modo_confianca_seletiva": "margem_decisao",
    }
    validar_config(cfg_base)
    for ruim in (
        {**cfg_base, "logit_norm_tau": 0.0},
        {**cfg_base, "focal_alpha_dep": 1.0},
        {**cfg_base, "vrex_beta": -0.1},
        {**cfg_base, "knn_k": 0},
    ):
        with pytest.raises(ValueError):
            validar_config(ruim)

    # Calibração usa métrica canônica quando disponível (com fallback legado explícito)
    cands = [LimiaresNLU(bio=0.4, decisao=0.5, dependencia=0.5, margem_dependencia=0.0),
             LimiaresNLU(bio=0.6, decisao=0.5, dependencia=0.5, margem_dependencia=0.0)]

    def eval_mock(_m, _ex, lim, **kw):
        if lim.bio == 0.4:
            return {
                "execucoes_indevidas": 0, "cobertura": 1.0, "cadeia_exata": {"taxa": 0.4},
                "canonico": {"cobertura": 1.0, "cadeia_exata": {"taxa": 0.95}},
            }
        return {
            "execucoes_indevidas": 0, "cobertura": 1.0, "cadeia_exata": {"taxa": 0.8},
            "canonico": {"cobertura": 1.0, "cadeia_exata": {"taxa": 0.8}},
        }

    monkeypatch.setattr(ciclo_nlu, "avaliar_desenvolvimento", eval_mock)
    escolhido_can, _ = ciclo_nlu._calibrar_limiares_cacheado(
        SimpleNamespace(versao_contrato="2.0.0"), [], cands, kwargs_dev={}, prazo_monotonic=None, ao_progresso=None
    )
    assert escolhido_can == cands[0]
    escolhido_leg, _ = ciclo_nlu._calibrar_limiares_cacheado(
        SimpleNamespace(versao_contrato="2.0.0"), [], cands, kwargs_dev={}, prazo_monotonic=None, ao_progresso=None,
        usar_metrica_canonica=False,
    )
    assert escolhido_leg == cands[1]
    monkeypatch.undo()

    # Construção de coreset knn_bank em ajustar_nlu fica em ckpt["knn_bank"], fora de ckpt["modelo"]
    torch.manual_seed(11)
    modelo = ModeloNLU(_EncLinear(dimensao=8), dimensao=8, cabecas_v7=True, versao_contrato="2.0.0", logit_norm_tau=0.05)
    with torch.no_grad():
        modelo.bio.weight.zero_()
        modelo.bio.bias.copy_(torch.tensor([0.0, 6.0, 0.0]))
        modelo.decisao.weight.zero_()
        modelo.decisao.bias.copy_(torch.tensor([0.0, 0.0, 6.0, 0.0, 0.0]))  # fora_escopo
    tok = TokenizerFalso()
    exemplos = []
    for papel in ("tr", "dv", "ca"):
        anot = AnotacaoNLU(
            versao="2.0.0", id=papel, familia_id=f"f_{papel}",
            entrada=EntradaNLU(pergunta="Receita", historico=[]),
            componentes=[ComponenteNLU(id="c0", trecho=Trecho(fonte="pergunta", inicio=0, fim=7, texto="Receita"), decisao="fora_escopo", depende_de=[])],
            esclarecimento=None,
        )
        exemplos.append(montar_exemplo(anot, tok, limite=16, orcamento_tokens=64))
    cfg_run = {
        "versao_contrato": "2.0.0",
        "classes_decisao": list(decisoes_para_versao("2.0.0")),
        "modelo": "fake",
        "revisao": "a" * 40,
        "epocas": 1,
        "acumulacao": 1,
        "taxa": 1e-3,
        "semente": 11,
        "cabecas_v7": True,
        "logit_norm_tau": 0.05,
        "knn_bank_tamanho": 16,
        "knn_k": 1,
        "candidatos_limiares": [{"bio": 0.5, "decisao": 0.5, "dependencia": 0.5, "margem_dependencia": 0.0}],
    }
    hashes = {"config": "h", "manifesto_dev": "hd", "manifesto_dev_calibracao": "hc"}
    ciclo_nlu.ajustar_nlu(
        modelo, [exemplos[0]], [exemplos[1]], dev_calibracao=[exemplos[2]],
        config=cfg_run, hashes=hashes, saida=tmp_path / "run_v7",
    )
    ckpt = torch.load(tmp_path / "run_v7" / "melhor.pt", weights_only=True)
    assert "knn_bank" in ckpt and ckpt["knn_bank"].ndim == 2 and ckpt["knn_bank"].shape[1] == 8
    assert not any(k.startswith("knn_bank") for k in ckpt["modelo"])
    assert "tau_knn" in ckpt["politica_seletiva"]


def test_deep_knn_seletividade_por_aridade_e_roteador() -> None:
    # Deep k-NN: fora_escopo bem-formado ID próximo ao bank passa; gibberish distante é rejeitado
    rng = np.random.default_rng(123)
    bank = np.zeros((20, 16), dtype=np.float32)
    bank[:10, 0] = 1.0  # cluster executar
    bank[10:, 1] = 1.0  # cluster fora_escopo
    bank = bank + 0.02 * rng.normal(size=bank.shape).astype(np.float32)

    emb_fora_id = np.zeros((1, 16), dtype=np.float32)
    emb_fora_id[0, 1] = 1.0
    emb_gibberish = np.zeros((1, 16), dtype=np.float32)
    emb_gibberish[0, 12] = 1.0

    dist_id = calcular_distancia_knn(emb_fora_id, bank, k=5)
    dist_oob = calcular_distancia_knn(emb_gibberish, bank, k=5)
    assert dist_id is not None and dist_oob is not None
    assert dist_id < 0.05 and dist_oob > 0.8

    pol = PoliticaSeletivaNLU(
        limiar_confianca=0.5,
        limiar_confianca_multi=0.85,
        max_componentes_aceitos=4,
        acao_fallback="clarificar",
        tau_knn=0.25,
        knn_k=5,
    )
    anot_fe = AnotacaoNLU(
        versao="2.0.0", id="fe", familia_id="ffe",
        entrada=EntradaNLU(pergunta="Receita de bolo?", historico=[]),
        componentes=[ComponenteNLU(id="c0", trecho=Trecho(fonte="pergunta", inicio=0, fim=15, texto="Receita de bolo"), decisao="fora_escopo", depende_de=[])],
        esclarecimento=None,
    )
    _, meta_fe = aplicar_politica_seletiva(anot_fe, confianca_cadeia=0.9, politica=pol, distancia_knn=dist_id)
    assert meta_fe["aceito_seletivo"] is True and meta_fe["motivo_roteamento"] == "aceito"

    _, meta_gib = aplicar_politica_seletiva(anot_fe, confianca_cadeia=0.9, politica=pol, distancia_knn=dist_oob)
    assert meta_gib["aceito_seletivo"] is False and meta_gib["motivo_roteamento"] == "knn_ood"

    # calcular_confianca_saidas com margem_decisao mede p_(1) - p_(2) pós-LogitNorm
    saidas_m = {
        "bio": np.array([[-10.0, 10.0, -10.0], [-10.0, -10.0, 10.0]], dtype=np.float32),
        "decisoes": np.array([[4.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        "dependencias": np.array([[-10.0]], dtype=np.float32),
    }
    conf_margem = calcular_confianca_saidas(saidas_m, [(0, 2)], modo_confianca="margem_decisao")
    assert 0.85 < conf_margem < 0.96

    # Seletividade estratificada por aridade: confiança 0.70 aceita em 1-comp, rejeita em multi-comp (0.85)
    anot_2 = AnotacaoNLU(
        versao="2.0.0", id="m2", familia_id="fm2",
        entrada=EntradaNLU(pergunta="Casos e óbitos", historico=[]),
        componentes=[
            ComponenteNLU(id="c0", trecho=Trecho(fonte="pergunta", inicio=0, fim=5, texto="Casos"), decisao="executar", depende_de=[]),
            ComponenteNLU(id="c1", trecho=Trecho(fonte="pergunta", inicio=8, fim=14, texto="óbitos"), decisao="executar", depende_de=["c0"]),
        ],
        esclarecimento=None,
    )
    assert aplicar_politica_seletiva(anot_fe, confianca_cadeia=0.70, politica=pol)[1]["aceito_seletivo"] is True
    assert aplicar_politica_seletiva(anot_2, confianca_cadeia=0.70, politica=pol)[1]["motivo_roteamento"] == "baixa_confianca"

    # Roteador registra divergencia_nlu_planejador quando clarificar é promovido por av.pronta
    class _CapLog(logging.Handler):
        def __init__(self) -> None:
            super().__init__()
            self.msgs: list[str] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.msgs.append(record.getMessage())

    logger_rot = logging.getLogger("epidemai.aplicacao.roteador_nlu")
    cap = _CapLog()
    logger_rot.addHandler(cap)
    logger_rot.setLevel(logging.INFO)
    try:
        res_clar = SimpleNamespace(
            anotacao=AnotacaoNLU(
                versao="2.0.0", id="r1", familia_id="fr1",
                entrada=EntradaNLU(pergunta="Casos SRAG", historico=[]),
                componentes=[ComponenteNLU(id="c0", trecho=Trecho(fonte="pergunta", inicio=0, fim=10, texto="Casos SRAG"), decisao="clarificar", depende_de=[])],
                esclarecimento=None,
            ),
            confianca=0.91,
            seletiva={"aceito_seletivo": True, "motivo_roteamento": "aceito"},
        )
        servico_av = SimpleNamespace(
            avaliar_consulta=lambda q, h: SimpleNamespace(acao="confirmar", pronta=True, resposta={"ok": True})
        )
        rot = RoteadorHibridoNLU(lambda: SimpleNamespace(predizer=lambda q, h: res_clar), provedor_consultas=SimpleNamespace(obter=lambda: servico_av))
        dec = rot.decidir("Casos SRAG", [])
        assert dec.modo == "consulta"
        assert dec.telemetria_nlu is not None
        assert dec.telemetria_nlu["divergencia_nlu_planejador"] is True
        assert any("Divergência NLU vs PlanejadorEncoder" in m for m in cap.msgs)

        # knn_ood mapeia para nlu_ood_knn sem vazar
        res_knn = SimpleNamespace(
            anotacao=res_clar.anotacao,
            confianca=0.91,
            seletiva={"aceito_seletivo": False, "motivo_roteamento": "knn_ood"},
        )
        dec_knn = RoteadorHibridoNLU(lambda: SimpleNamespace(predizer=lambda q, h: res_knn)).decidir("asdf qwer", [])
        assert dec_knn.resposta_direta is not None and dec_knn.resposta_direta["motivo"] == "nlu_ood_knn"
    finally:
        logger_rot.removeHandler(cap)


def test_servico_nlu_carrega_v7_com_knn_bank_e_benchmark_cpu_numpy(tmp_path: Path, monkeypatch) -> None:
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers

    ov = pytest.importorskip("openvino")
    del ov

    D = 16
    revisao = "c" * 40
    modelo = ModeloNLU(_EncLinear(dimensao=D), dimensao=D, cabecas_v7=True, versao_contrato="2.0.0", logit_norm_tau=0.04)
    modelo.eval()
    ckpt_path = tmp_path / "melhor.pt"
    knn_bank = torch.randn((128, D), dtype=torch.float16)
    cfg_ckpt = {
        "limite": 64, "orcamento_tokens": 128, "versao_contrato": "2.0.0",
        "classes_decisao": list(decisoes_para_versao("2.0.0")),
        "revisao": revisao, "cabecas_v7": True, "logit_norm_tau": 0.04, "quebrar_digitos_datas": True,
        "modo_confianca_seletiva": "margem_decisao",
    }
    torch.save({
        "modelo": modelo.state_dict(),
        "knn_bank": knn_bank,
        "config": cfg_ckpt,
        "limiares": {"bio": 0.5, "decisao": 0.2, "dependencia": 0.5, "margem_dependencia": 0.0},
        "politica_seletiva": {"limiar_confianca": 0.1, "max_componentes_aceitos": 4, "acao_fallback": "clarificar", "tau_knn": 1.9, "knn_k": 5},
    }, ckpt_path)
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    # Monta diretório OpenVINO sintético com norberto_heads.safetensors (sem relacao_temporal) + knn_bank.safetensors
    ov_dir = tmp_path / "ov"
    ov_dir.mkdir()
    ov_xml = ov_dir / "norberto_encoder_int8.xml"
    ov_xml.write_text("<net/>", encoding="utf-8")
    heads = {k: v.contiguous() for k, v in modelo.state_dict().items() if not k.startswith(("encoder.", "relacao_temporal."))}
    heads_path = ov_dir / "norberto_heads.safetensors"
    save_file(heads, str(heads_path))
    knn_path = ov_dir / "knn_bank.safetensors"
    save_file({"knn_bank": knn_bank.contiguous()}, str(knn_path))

    vocab = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "[PAD]": 3, "Casos": 4, "2026": 5, "2": 6, "0": 7, "6": 8}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(str(ov_dir / "tokenizer.json"))

    meta = {
        "checkpoint_sha256": ckpt_sha,
        "heads_sha256": hashlib.sha256(heads_path.read_bytes()).hexdigest(),
        "knn_bank_arquivo": "knn_bank.safetensors",
        "knn_bank_sha256": hashlib.sha256(knn_path.read_bytes()).hexdigest(),
        "hidden_size": D,
        "token_especiais": {"inicio": 1, "fim": 2, "pad": 3},
        "config": cfg_ckpt,
        "logit_norm_tau": 0.04,
        "quebrar_digitos_datas": True,
        "limiares": {"bio": 0.5, "decisao": 0.2, "dependencia": 0.5, "margem_dependencia": 0.0},
        "politica_seletiva": {"limiar_confianca": 0.1, "max_componentes_aceitos": 4, "acao_fallback": "clarificar", "tau_knn": 1.9, "knn_k": 5},
    }
    (ov_dir / "norberto_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    class _FakeCompiled:
        def create_infer_request(self):
            return SimpleNamespace(infer=lambda inp: {"last_hidden_state": np.ones((inp["input_ids"].shape[0], inp["input_ids"].shape[1], D), dtype=np.float32)})

    monkeypatch.setattr("epidemai.nlu.servico.obter_core_openvino", lambda: SimpleNamespace(compile_model=lambda *a, **kw: _FakeCompiled()))

    srv = ServicoNLU(
        checkpoint=ckpt_path,
        base="dummy",
        revisao=revisao,
        config={"limite": 64, "orcamento_tokens": 128, "revisao": revisao, "versao_contrato": "2.0.0",
                "classes_decisao": list(decisoes_para_versao("2.0.0")), "openvino_encoder_xml": str(ov_xml)},
        sha256_checkpoint=ckpt_sha,
    )
    assert srv._motor_numpy is not None
    assert srv._motor_numpy.cabecas_v7 is True
    assert srv._motor_numpy.logit_norm_tau == pytest.approx(0.04)
    assert srv._motor_numpy.quebrar_digitos_datas is True
    assert srv._knn_bank is not None and srv._knn_bank.shape == (128, D)
    assert _mesclar_config_artefato({"limite": 64, "orcamento_tokens": 128}, meta)["logit_norm_tau"] == pytest.approx(0.04)

    # Benchmark rápido de latência CPU NumPy das cabeças v7 + k-NN (1024x768)
    D_bench = 768
    m_bench = ModeloNLU(_EncLinear(dimensao=D_bench), dimensao=D_bench, cabecas_v7=True, versao_contrato="2.0.0", logit_norm_tau=0.04)
    heads_b = {k: v.detach().cpu().numpy() for k, v in m_bench.state_dict().items() if not k.startswith(("encoder.", "relacao_temporal."))}
    motor_b = MotorNLUNumPy(
        infer_request=SimpleNamespace(infer=lambda x: {}),
        tokenizer=SimpleNamespace(),
        pesos_heads=heads_b,
        id_inicio=1, id_fim=2, id_pad=3,
        cabecas_v5=True, cabecas_v6=True, cabecas_v7=True, usar_crf=True,
        versao_contrato="2.0.0", logit_norm_tau=0.04,
    )
    est_np = np.random.randn(24, D_bench).astype(np.float32)
    bank_np = np.random.randn(1024, D_bench).astype(np.float32)
    spans_b = [(0, 6), (7, 14), (15, 22)]
    tempos_ms: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        _ = motor_b._emitir_bio(est_np)
        _, embs_b = motor_b.prever_spans_e_embeddings(est_np, spans_b)
        _ = calcular_distancia_knn(embs_b, bank_np, k=10)
        tempos_ms.append((time.perf_counter() - t0) * 1000.0)
    p95_ms = float(np.percentile(tempos_ms, 95))
    assert p95_ms < 250.0, f"Cabeças v7 + k-NN NumPy acima do esperado: p95={p95_ms:.2f}ms"


def test_exportar_norberto_int8_exporta_knn_bank_e_omite_relacao_temporal(tmp_path: Path, monkeypatch) -> None:
    from safetensors.numpy import load_file as load_np
    from tokenizers import Tokenizer, models, pre_tokenizers
    import huggingface_hub
    import transformers
    from experiments.nlu_caminho_b import exportar_int8_stack

    D = 8
    modelo = ModeloNLU(_EncLinear(dimensao=D), dimensao=D, cabecas_v7=True, versao_contrato="2.0.0", logit_norm_tau=0.04)
    ckpt = tmp_path / "melhor_fp16.pt"
    knn_bank = torch.randn((16, D), dtype=torch.float16)
    torch.save({
        "modelo": {k: v for k, v in modelo.state_dict().items()},
        "knn_bank": knn_bank,
        "config": {
            "modelo": "Itau-Unibanco/NorBERTo-base",
            "revisao": "a" * 40,
            "cabecas_v7": True,
            "logit_norm_tau": 0.04,
            "quebrar_digitos_datas": True,
        },
        "limiares": {"bio": 0.5, "decisao": 0.5, "dependencia": 0.5, "margem_dependencia": 0.0},
        "politica_seletiva": {"limiar_confianca": 0.4, "tau_knn": 0.5, "knn_k": 5},
    }, ckpt)

    snap_dir = tmp_path / "snap"
    snap_dir.mkdir()
    tok = Tokenizer(models.WordLevel(vocab={"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "[PAD]": 3}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(str(snap_dir / "tokenizer.json"))

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **kw: str(snap_dir))
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        classmethod(lambda cls, *a, **kw: SimpleNamespace(cls_token_id=1, sep_token_id=2, pad_token_id=3)),
    )
    monkeypatch.setattr(
        exportar_int8_stack,
        "comprimir_pesos_openvino_int8",
        lambda src, dst: (dst.write_text("<net/>"), dst.with_suffix(".bin").write_bytes(b"1234"), {"comprimido": True})[2],
    )

    destino = tmp_path / "ov_out"
    res = exportar_int8_stack.exportar_norberto_int8(ckpt_path=ckpt, src_xml=tmp_path / "src.xml", destino=destino)
    assert Path(res["destino"]).exists()
    heads_carregadas = load_np(str(destino / "norberto_heads.safetensors"))
    assert not any(k.startswith("relacao_temporal.") for k in heads_carregadas)
    assert "attn_span_nucleo.weight" in heads_carregadas
    assert (destino / "knn_bank.safetensors").is_file()
    meta = json.loads((destino / "norberto_meta.json").read_text(encoding="utf-8"))
    assert meta["knn_bank_arquivo"] == "knn_bank.safetensors"
    assert len(meta["knn_bank_sha256"]) == 64
    assert meta["logit_norm_tau"] == pytest.approx(0.04)
    assert meta["quebrar_digitos_datas"] is True


def test_norberto_real_tokenizer_simetria_2024_vs_2026() -> None:
    tok_path = Path("data/models/nlu-caminho-b-v3_2/openvino_int8/tokenizer.json")
    if not tok_path.is_file():
        pytest.skip("tokenizer.json local do NorBERTo ausente")
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    e24 = EntradaNLU(pergunta="Casos de dengue em 2024", historico=[])
    e26 = EntradaNLU(pergunta="Casos de dengue em 2026", historico=[])
    r24 = preparar_entrada_rust(
        e24, tok, id_inicio=0, id_fim=2, id_pad=1,
        limite=32, orcamento_tokens=64, data_referencia="2026-12-07", quebrar_digitos_datas=True,
    )
    r26 = preparar_entrada_rust(
        e26, tok, id_inicio=0, id_fim=2, id_pad=1,
        limite=32, orcamento_tokens=64, data_referencia="2026-12-07", quebrar_digitos_datas=True,
    )
    m24 = [m for b in r24["mapa_tokens"] for m in b if m is not None]
    m26 = [m for b in r26["mapa_tokens"] for m in b if m is not None]
    assert len(m24) == len(m26)
    for m in m26:
        if m["fonte"] == "pergunta":
            assert e26.pergunta[m["inicio"]:m["fim"]] == m["texto"]
