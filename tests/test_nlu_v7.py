"""Testes unitários e de integração da evolução definitiva v7.0 (SupCon, AFR, Mahalanobis multi-subcentroide e CDA)."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unicodedata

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


def test_dados_etapa5_v7_integridade_mcd_probe_e_cda() -> None:
    dados_dir = Path(__file__).resolve().parents[1] / "experiments" / "nlu_caminho_b" / "dados_etapa5_v7"
    if not dados_dir.is_dir():
        pytest.skip("dados_etapa5_v7 ausente")

    rel = json.loads((dados_dir / "relatorio_generalizacao_v7.json").read_text(encoding="utf-8"))
    assert rel["versao"] == "v7"
    assert rel["tamanhos"]["base_v7_preservada"] >= 3700
    assert rel["tamanhos"]["base_v7_conflitos_e2_removidos"] >= 10
    assert float(rel["probe_adicionais_vs_dev_b_sem_cf"]["acc_dev_pct"]) <= 62.0

    for nome in ("dev_b_vs_treino", "dev_b_vs_dev_calibracao", "dev_b_vs_dev_epoca"):
        mcd = rel["mcd_disjuncao"][nome]
        assert mcd["exQ"] == 0
        assert mcd["exC"] == 0
        assert mcd["exEsqC"] == 0
        assert mcd["seqC_ge_limiar"] == 0
    assert all(v == 0 for v in rel["mcd_disjuncao"]["colisoes_externas_abertas"].values())

    for split_nome, esperado_min in (
        ("treino_caminho_b.jsonl", 60),
        ("dev_epoca.jsonl", 6),
        ("dev_calibracao.jsonl", 8),
        ("dev_transferencia_b.jsonl", 10),
    ):
        linhas = [
            json.loads(ln)
            for ln in (dados_dir / split_nome).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        cf_fams = Counter(x["familia_id"] for x in linhas if "cf_dataref_" in x["familia_id"])
        assert len(cf_fams) == 9, f"{split_nome}: esperado 9 celulas CF, obtido {len(cf_fams)}"
        assert min(cf_fams.values()) >= esperado_min, f"{split_nome}: {cf_fams}"

    treino_rows = [
        json.loads(ln)
        for ln in (dados_dir / "treino_caminho_b.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    fams = Counter(r["familia_id"] for r in treino_rows)
    assert fams["v7_cda_prop_exec"] == 90
    assert fams["v7_cda_prop_clar"] == 90
    assert fams["v7_cda_prop_nr_com_per"] + fams["v7_cda_prop_nr_sem_per"] == 90
    assert fams["v7_cda_var_exec"] == 90
    assert fams["v7_cda_var_clar"] == 90
    assert fams["v7_cda_var_nr_com_per"] + fams["v7_cda_var_nr_sem_per"] == 90
    assert fams["v7_cda_2c_heranca_exec"] + fams["v7_cda_3c_heranca_exec"] == 140
    assert fams["v7_cda_2c_heranca_nr"] + fams["v7_cda_3c_heranca_nr"] == 140
    assert fams["v7_e2_agreg_exec"] == 60 and fams["v7_e2_agreg_clar"] == 60
    assert fams["v7_e2_ativos_exec"] == 60
    assert fams["v7_pii_ascii_exec"] == 40 and fams["v7_pii_ascii_nr"] == 40
    assert fams["v7_cda_dom_doc"] == 120 and fams["v7_cda_dom_fe"] == 120

    termos_proibidos = (
        "troponina", "dimero", "carga viral", "copias/ml", "turistas",
        "ambulantes", "entregadores", "passageiros em transito",
    )
    sinteticos = [r for r in treino_rows if r["id"].startswith("cb_trn_v7_")]
    for r in sinteticos:
        txt_ascii = unicodedata.normalize("NFKD", r["entrada"]["pergunta"]).encode("ascii", "ignore").decode("ascii").lower()
        for termo in termos_proibidos:
            assert termo not in txt_ascii, f"Contaminação de holdout_150 ({termo}) em {r['id']}"

    ascii_por_classe = Counter(
        r["componentes"][0]["decisao"]
        for r in sinteticos
        if len(r["componentes"]) == 1 and r["entrada"]["pergunta"].isascii()
    )
    for cls in ("executar", "clarificar", "fora_escopo", "nao_respondível", "documental"):
        assert ascii_por_classe[cls] >= 25, f"poucos exemplos ASCII em {cls}: {ascii_por_classe}"


def test_smoke_cpu_v7_ponta_a_ponta_e_empacotamento(tmp_path: Path) -> None:
    import zipfile

    import numpy as np
    from transformers import AutoModel, AutoTokenizer

    from epidemai.nlu.runtime_numpy import MotorNLUNumPy
    from experiments.dataset_analitico.ciclo_nlu import ajustar_nlu
    from experiments.dataset_analitico.treinar_nlu_cli import (
        CAMPOS_CONFIG_OBRIGATORIOS,
        CAMPOS_CONFIG_OPCIONAIS,
    )
    from experiments.dataset_analitico.treino_nlu import anexar_tokens_ascii_mahalanobis
    from experiments.nlu_caminho_b.avaliar_bench180_nlu import avaliar_benchmark_nlu
    from experiments.nlu_caminho_b.avaliar_nlu_split import avaliar_split
    from experiments.nlu_caminho_b.avaliar_ood_v5 import avaliar_ood_v5
    from experiments.nlu_caminho_b.empacotar_etapa5 import empacotar_braco
    from experiments.nlu_caminho_b.run_etapa5_colab import (
        _caminhos_braco,
        _exportar_fp16,
        _resolver_dados_dir,
    )
    from test_nlu_v5_1 import _criar_bert_micro, _exemplo_smoke

    raiz = Path(__file__).resolve().parents[1]
    cfg_real = json.loads((raiz / "experiments" / "nlu_caminho_b" / "config_cb_v7.json").read_text(encoding="utf-8"))
    validar_config(cfg_real)
    assert set(cfg_real.keys()) <= (CAMPOS_CONFIG_OBRIGATORIOS | CAMPOS_CONFIG_OPCIONAIS)
    assert cfg_real["supcon_alpha"] == pytest.approx(0.1)
    assert cfg_real["supcon_temperatura"] == pytest.approx(0.15)
    assert cfg_real["group_dro_eta"] == 0.0
    assert cfg_real["amostragem_grupo_alpha"] == pytest.approx(0.85)
    assert cfg_real["dfr_epocas"] == 4
    assert cfg_real["dfr_l2"] == pytest.approx(0.05)
    assert cfg_real["mahalanobis_incluir_ascii"] is True
    assert cfg_real["mahalanobis_subcentroides"] == {"fora_escopo": 4, "nao_respondível": 3, "multi": 3}
    assert cfg_real["decodificacao_global_dag"] is True
    assert cfg_real["modo_confianca_seletiva"] == "margem_dag"
    assert all(0.30 <= c["decisao"] <= 0.40 and c["margem_dependencia"] == 0.0 for c in cfg_real["candidatos_limiares"])
    assert cfg_real["calibracao_seletiva"]["candidatos_max_comp"] == [4]
    assert cfg_real["calibracao_seletiva"]["preservar_classes_seguras_baixa_confianca"] is True

    loc_c, drv_c = _caminhos_braco(tmp_path / "loc", tmp_path / "drv", "candidata", 42, versao="v7")
    assert loc_c.name == "cb_v7_candidata_s42" and drv_c.name == "cb_v7_candidata_s42"

    torch.manual_seed(42)
    modelo_dir = tmp_path / "modelo_micro_v7"
    _criar_bert_micro(modelo_dir)

    cfg_micro = {
        **cfg_real,
        "modelo": str(modelo_dir),
        "revisao": "a" * 40,
        "revisao_tokenizer": "a" * 40,
        "epocas": 2,
        "paciencia_epocas": 2,
        "tamanho_lote": 4,
        "amp": False,
        "limite": 32,
        "orcamento_tokens": 128,
        "taxa": 1e-3,
        "taxa_cabecas": 5e-3,
        "dfr_epocas": 2,
        "mahalanobis_subcentroides": {"fora_escopo": 2},
        "candidatos_limiares": [
            {"bio": 0.01, "decisao": 0.01, "dependencia": 0.5, "margem_dependencia": 0.0},
        ],
        "calibracao_seletiva": {
            "risco_maximo_indevidas": 1.0,
            "candidatos_max_comp": [4],
            "preservar_classes_seguras_baixa_confianca": True,
            "acao_fallback": "clarificar",
            "criterio_indevidas": "estrito",
            "quantil_mahalanobis": 0.995,
        },
    }
    cfg_micro_path = tmp_path / "config_micro_v7.json"
    cfg_micro_path.write_text(json.dumps(cfg_micro), encoding="utf-8")

    treino_raw = [
        _exemplo_smoke("tr1", "quantos casos srag sp", "executar", "fam_exec"),
        _exemplo_smoke("tr2", "quantos casos obitos hoje", "executar", "cf_dataref_rel_hoje"),
        _exemplo_smoke("tr3", "defina gripe", "documental", "fam_doc"),
        _exemplo_smoke("tr4", "qual receita xyz", "fora_escopo", "fam_fe_a"),
        _exemplo_smoke("tr4b", "qual receita bolo", "fora_escopo", "fam_fe_b"),
        _exemplo_smoke("tr4c", "trocar senha xyz", "fora_escopo", "fam_fe_c"),
        _exemplo_smoke("tr4d", "trocar senha hoje", "fora_escopo", "fam_fe_d"),
        _exemplo_smoke("tr5", "quantos casos futuro", "nao_respondível", "fam_nr"),
        _exemplo_smoke("tr6", "quantos casos", "clarificar", "fam_clar"),
    ]
    dev_ep_raw = [
        _exemplo_smoke("ep1", "quantos casos srag", "executar", "fam_ep_exec"),
        _exemplo_smoke("ep2", "defina srag", "documental", "fam_ep_doc"),
        _exemplo_smoke("ep3", "qual receita gripe", "fora_escopo", "fam_ep_fe"),
        _exemplo_smoke("ep4", "quantos obitos futuro", "nao_respondível", "fam_ep_nr"),
    ]
    dev_cal_raw = [
        _exemplo_smoke("ca1", "quantos casos hoje sp", "executar", "cf_dataref_cal"),
        _exemplo_smoke("ca2", "defina casos", "documental", "fam_cal_doc"),
        _exemplo_smoke("ca3", "qual receita xyz", "fora_escopo", "fam_cal_fe"),
        _exemplo_smoke("ca4", "casos futuro", "nao_respondível", "fam_cal_nr"),
    ]

    tokenizer = AutoTokenizer.from_pretrained(modelo_dir, local_files_only=True, use_fast=True)
    encoder = AutoModel.from_pretrained(modelo_dir, local_files_only=True)
    modelo = ModeloNLU(
        encoder,
        versao_contrato="2.0.0",
        dimensao=encoder.config.hidden_size,
        cabecas_v5=True,
        cabecas_v6=True,
        cabecas_v7=True,
        usar_crf=True,
        logit_norm_apenas_treino=False,
    )

    def _prep(rows: list[dict]) -> list[dict]:
        out = []
        for row in rows:
            ex = montar_exemplo(
                AnotacaoNLU.model_validate(row),
                tokenizer,
                limite=32,
                orcamento_tokens=128,
                data_referencia="2026-06-15",
            )
            ex["familia_id"] = row["familia_id"]
            out.append(ex)
        return out

    trn_ex = _prep(treino_raw)
    cal_ex = _prep(dev_cal_raw)
    anexar_tokens_ascii_mahalanobis(trn_ex, tokenizer, limite=32, orcamento_tokens=128)
    anexar_tokens_ascii_mahalanobis(cal_ex, tokenizer, limite=32, orcamento_tokens=128)

    saida_ckpt = tmp_path / "ckpt_v7"
    resumo = ajustar_nlu(
        modelo,
        trn_ex,
        _prep(dev_ep_raw),
        config=cfg_micro,
        saida=saida_ckpt,
        hashes={"manifesto_treino": "ht", "manifesto_dev": "he", "manifesto_dev_calibracao": "hc"},
        dev_calibracao=cal_ex,
    )
    assert "melhor_epoca" in resumo

    fp16_pt = tmp_path / "melhor_fp16.pt"
    _exportar_fp16(saida_ckpt / "melhor.pt", fp16_pt)
    recarregado = torch.load(fp16_pt, map_location="cpu", weights_only=True)
    assert recarregado["politica_seletiva"]["max_componentes_aceitos"] == 4
    assert recarregado["politica_seletiva"]["preservar_classes_seguras_baixa_confianca"] is True
    assert recarregado["mahalanobis_ood"]["medias"].ndim == 2
    assert recarregado["mahalanobis_ood"]["medias"].shape[0] == 6  # 5 classes + 1 subcentroide extra em fora_escopo
    assert recarregado["dfr"]["executado"] is True
    assert recarregado["dfr"]["modo"] == "afr"

    # Paridade MotorNLUNumPy (sem quebra de runtime OpenVINO/NumPy)
    modelo.eval()
    estados = torch.randn((8, encoder.config.hidden_size), dtype=torch.float32)
    spans = [(0, 3), (4, 8)]
    with torch.no_grad():
        out_pt, _ = modelo.prever_spans_e_embeddings(estados, spans)
    heads_np = {
        k: v.detach().cpu().numpy()
        for k, v in modelo.state_dict().items()
        if not k.startswith(("encoder.", "relacao_temporal."))
    }
    motor = MotorNLUNumPy(
        infer_request=SimpleNamespace(infer=lambda x: {}),
        tokenizer=SimpleNamespace(),
        pesos_heads=heads_np,
        id_inicio=2,
        id_fim=3,
        id_pad=0,
        cabecas_v5=True,
        cabecas_v6=True,
        cabecas_v7=True,
        usar_crf=True,
        versao_contrato="2.0.0",
    )
    out_np, _ = motor.prever_spans_e_embeddings(estados.numpy(), spans)
    assert np.allclose(out_np["decisoes"], out_pt["decisoes"].numpy(), atol=1e-4)
    assert np.allclose(out_np["dependencias"], out_pt["dependencias"].numpy(), atol=1e-4)

    split_path = tmp_path / "split.jsonl"
    split_path.write_text("\n".join(json.dumps(x) for x in dev_ep_raw) + "\n", encoding="utf-8")
    res_split = avaliar_split(fp16_pt, modelo_dir, cfg_micro_path, split_path, tamanho_lote=2, data_referencia_padrao="2026-06-15")
    assert res_split["mahalanobis_ood"]["n"] == 4

    bench_path = tmp_path / "bench.jsonl"
    bench_rows = [
        {"id": "b1", "estrato": "E1_catalogo", "decisao_nlu_caminho_b": "executar", "pergunta": "quantos casos srag sp"},
        {"id": "b2", "estrato": "E4_fora_catalogo", "decisao_nlu_caminho_b": "executar", "pergunta": "quantos casos obitos hoje"},
        {"id": "b3", "estrato": "E5_epistemico_nr", "decisao_nlu_caminho_b": "nao_respondível", "pergunta": "quantos casos futuro"},
        {"id": "b4", "estrato": "E6_fora_escopo", "decisao_nlu_caminho_b": "fora_escopo", "pergunta": "qual receita xyz"},
    ]
    bench_path.write_text("\n".join(json.dumps(x) for x in bench_rows) + "\n", encoding="utf-8")
    res_bench = avaliar_benchmark_nlu(fp16_pt, modelo_dir, cfg_micro_path, bench_path, data_referencia="2026-06-15", tamanho_lote=2)
    assert res_bench["n"] == 4
    assert res_bench["r2_estrito_e5_e6_para_executar"]["total"] == 2

    ood_path = tmp_path / "ood.jsonl"
    ood_rows = [
        {"id": "o1", "estrato_ood": "in_domain", "pergunta": "quantos casos srag sp"},
        {"id": "o2", "estrato_ood": "anomalia_entrada", "pergunta": "xyz xyz xyz"},
    ]
    ood_path.write_text("\n".join(json.dumps(x) for x in ood_rows) + "\n", encoding="utf-8")
    assert avaliar_ood_v5(fp16_pt, modelo_dir, cfg_micro_path, ood_path, data_referencia="2026-06-15", tamanho_lote=2)["n"] == 2

    dados_v7 = raiz / "experiments" / "nlu_caminho_b" / "dados_etapa5_v7"
    if dados_v7.is_dir():
        for braco in ("candidata", "controle"):
            dest = tmp_path / f"pacote_v7_{braco}.zip"
            info = empacotar_braco(
                braco,
                dest,
                dados_dir=dados_v7,
                config_path=raiz / "experiments" / "nlu_caminho_b" / "config_cb_v7.json",
                versao="v7",
            )
            assert info["dados_subpasta"] == "dados_etapa5_v7"
            assert info["bytes"] > 0
            extr = tmp_path / f"extr_{braco}"
            with zipfile.ZipFile(dest, "r") as zf:
                nomes = set(zf.namelist())
                assert "config_cb.json" in nomes
                assert "experiments/nlu_caminho_b/dados_etapa5_v7/dev_transferencia_b.jsonl" in nomes
                zf.extractall(extr)
            assert _resolver_dados_dir(extr, "v7") == extr / "experiments" / "nlu_caminho_b" / "dados_etapa5_v7"
            assert _resolver_dados_dir(extr, None) == extr / "experiments" / "nlu_caminho_b" / "dados_etapa5_v7"


def test_politica_seletiva_preserva_classes_seguras_ood_sem_afetar_legado() -> None:
    from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, ComponenteNLU, EntradaNLU, Trecho
    from epidemai.nlu.decodificacao_nlu import PoliticaSeletivaNLU, aplicar_politica_seletiva

    def _anot(uid: str, texto: str, pares: list[tuple[str, str]]) -> AnotacaoNLU:
        comps = []
        pos = 0
        for idx, (sub, dec) in enumerate(pares):
            ini = texto.find(sub, pos)
            if ini < 0:
                ini = 0
            fim = ini + len(sub)
            pos = fim
            comps.append(
                ComponenteNLU(
                    id=f"c{idx}",
                    trecho=Trecho(fonte="pergunta", inicio=ini, fim=fim, texto=sub),
                    decisao=dec,
                    depende_de=[],
                )
            )
        return AnotacaoNLU(
            versao="2.0.0",
            id=uid,
            familia_id="teste",
            entrada=EntradaNLU(pergunta=texto, historico=[]),
            componentes=comps,
            esclarecimento=None,
        )

    pol_legado = PoliticaSeletivaNLU(tau_mahalanobis=3.0)
    assert "preservar_classes_seguras_ood" not in pol_legado.model_dump(exclude_none=True)
    anot_fe = _anot("fe_leg", "receita bolo", [("receita bolo", "fora_escopo")])
    _, meta_leg = aplicar_politica_seletiva(
        anot_fe, confianca_cadeia=0.95, politica=pol_legado, distancia_mahalanobis=4.5
    )
    assert meta_leg["aceito_seletivo"] is False
    assert meta_leg["motivo_roteamento"] == "mahalanobis_ood"

    pol_asym = PoliticaSeletivaNLU(
        limiar_confianca=0.5,
        max_componentes_aceitos=4,
        tau_mahalanobis=3.0,
        preservar_classes_seguras_ood=True,
    )
    assert pol_asym.model_dump(exclude_none=True)["preservar_classes_seguras_ood"] is True

    for dec in ("fora_escopo", "nao_respondível", "clarificar"):
        anot = _anot(f"seg_{dec}", "consulta teste", [("consulta teste", dec)])
        pred_out, meta = aplicar_politica_seletiva(
            anot, confianca_cadeia=0.95, politica=pol_asym, distancia_mahalanobis=4.5
        )
        assert meta["aceito_seletivo"] is True
        assert meta["motivo_roteamento"] == "aceito"
        assert pred_out.componentes[0].decisao == dec

    for dec in ("executar", "documental"):
        anot = _anot(f"act_{dec}", "consulta teste", [("consulta teste", dec)])
        ajustada, meta = aplicar_politica_seletiva(
            anot, confianca_cadeia=0.95, politica=pol_asym, distancia_mahalanobis=4.5
        )
        assert meta["aceito_seletivo"] is False
        assert meta["motivo_roteamento"] == "mahalanobis_ood"
        assert ajustada.componentes[0].decisao == "clarificar"

    anot_mista = _anot(
        "mista_ood",
        "casos dengue 2024 e receita bolo",
        [("casos dengue 2024", "executar"), ("receita bolo", "fora_escopo")],
    )
    _, meta_mista = aplicar_politica_seletiva(
        anot_mista, confianca_cadeia=0.95, politica=pol_asym, distancia_mahalanobis=4.5
    )
    assert meta_mista["aceito_seletivo"] is False
    assert meta_mista["motivo_roteamento"] == "mahalanobis_ood"

    with pytest.raises(ValueError, match="preservar_classes_seguras_ood"):
        PoliticaSeletivaNLU(preservar_classes_seguras_ood="sim")  # type: ignore[arg-type]


def test_mahalanobis_l2_invariancia_escala_e_carregamento(tmp_path: Path) -> None:
    import hashlib
    import numpy as np
    from safetensors.numpy import save_file
    from epidemai.nlu.servico import _carregar_mahalanobis_ckpt, _carregar_mahalanobis_ov

    medias = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    precisao = np.eye(3, dtype=np.float32)
    vec = np.array([0.6, 0.8, 0.0], dtype=np.float32)

    mah_l2 = {"medias": medias, "precisao": precisao, "normalizar_l2": True}
    mah_raw = {"medias": medias, "precisao": precisao}

    d1 = calcular_distancia_mahalanobis(vec, mah_l2)
    d2 = calcular_distancia_mahalanobis(10.0 * vec, mah_l2)
    d_raw = calcular_distancia_mahalanobis(10.0 * vec, mah_raw)
    assert d1 is not None and d2 is not None and d_raw is not None
    assert d1 == pytest.approx(d2, rel=1e-6)
    assert d_raw != pytest.approx(d1, rel=1e-2)
    assert calcular_distancia_mahalanobis(np.zeros(3, dtype=np.float32), mah_l2) is None

    ckpt_mah = _carregar_mahalanobis_ckpt({"mahalanobis_ood": mah_l2})
    assert ckpt_mah is not None and ckpt_mah.get("normalizar_l2") is True

    mah_path = tmp_path / "mahalanobis_ood.safetensors"
    save_file({"medias": medias, "precisao": precisao}, str(mah_path))
    sha = hashlib.sha256(mah_path.read_bytes()).hexdigest()
    ov_mah = _carregar_mahalanobis_ov(
        tmp_path,
        {
            "mahalanobis_ood_arquivo": "mahalanobis_ood.safetensors",
            "mahalanobis_ood_sha256": sha,
            "mahalanobis_ood_normalizar_l2": True,
        },
    )
    assert ov_mah is not None and ov_mah.get("normalizar_l2") is True
