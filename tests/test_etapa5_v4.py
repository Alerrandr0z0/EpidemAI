"""Testes unitários e de regressão da Etapa 5 v4 (generalização, BPE temporal, [DATA_REF], T-scaling, CAD e empacotamento)."""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

import torch
from torch import nn

from epidemai.nlu.contrato_nlu_unificado import (
    AnotacaoNLU,
    ComponenteNLU,
    EntradaNLU,
    Trecho,
)
from experiments.dataset_analitico.ciclo_nlu import _calibrar_temperatura_decisao
from experiments.dataset_analitico.treinar_nlu_cli import validar_config
from experiments.dataset_analitico.treino_nlu import montar_exemplo
from experiments.nlu_caminho_b.auditoria_generalizacao import (
    auditar_atalhos_lexicais,
    auditar_cobertura_temporal_bpe,
    auditar_probe_linear_tfidf,
    auditar_topologia_e_conectores,
)
from experiments.nlu_caminho_b.empacotar_etapa5 import empacotar_braco
from experiments.nlu_caminho_b.gerar_dados_etapa5 import _norm
from experiments.nlu_caminho_b.gerar_dados_etapa5_v4 import (
    _balancear_esqueletos_v7,
    _realinhar_base_v7_temporal,
)
from experiments.nlu_caminho_b.preflight_dados import (
    verificar_dados,
    verificar_qualidade_estrutural,
)
from test_tokens_nlu import TokenizerEspacoInicial

RAIZ = Path(__file__).resolve().parents[1]
DADOS_V4 = RAIZ / "experiments" / "nlu_caminho_b" / "dados_etapa5_v4"
CONFIG_V4 = RAIZ / "experiments" / "nlu_caminho_b" / "config_cb_v4.json"


def _item(item_id: str, fam: str, pergunta: str, decisao: str) -> AnotacaoNLU:
    return AnotacaoNLU(
        versao="2.0.0",
        id=item_id,
        familia_id=fam,
        entrada=EntradaNLU(pergunta=pergunta, historico=[]),
        componentes=[
            ComponenteNLU(
                id="c0",
                trecho=Trecho(fonte="pergunta", inicio=0, fim=len(pergunta), texto=pergunta),
                decisao=decisao,  # type: ignore[arg-type]
                depende_de=[],
            )
        ],
        esclarecimento=None,
    )


def test_realinhar_base_v7_temporal_preserva_offsets_exatos():
    pergunta = "Quantos casos de dengue houve em Natal de 05/03/2023 a 20/03/2023?"
    base = [
        _item("t0", "fam0", pergunta, "executar"),
        _item("t1", "fam1", "Explique o manual de dengue vigente em 2023.", "documental"),
    ]
    realinhados, datas_ref = _realinhar_base_v7_temporal(base, seed=7, p_shift=1.0)
    assert len(realinhados) == 2
    assert set(datas_ref) == {"t0", "t1"}
    for it in realinhados:
        for comp in it.componentes:
            assert it.entrada.pergunta[comp.trecho.inicio : comp.trecho.fim] == comp.trecho.texto
    # Anos tem o mesmo comprimento (4 caracteres): offsets dos componentes permanecem preservados
    assert len(realinhados[0].entrada.pergunta) == len(pergunta)
    assert realinhados[1].entrada.pergunta == "Explique o manual de dengue vigente em 2023."


def test_balancear_esqueletos_v7_limita_repeticoes():
    itens = [
        _item(f"id_{i}", f"fam_{i}", f"Informe a renda familiar liquida em cidade {i}", "nao_respondível")
        for i in range(30)
    ]
    podados = _balancear_esqueletos_v7(itens, max_por_prefixo=8)
    assert len(podados) == 8


def test_auditoria_generalizacao_detecta_atalho_bpe_topologia_e_probe():
    treino = [
        _item(f"tr_{i}", "f_nr", f"Qual a renda familiar liquida do paciente {i} em 2028?", "nao_respondível")
        for i in range(30)
    ] + [
        _item(f"ex_{i}", "f_ex", f"Quantos obitos de dengue em 01/02/2025 a 15/02/2025 em Natal {i}?", "executar")
        for i in range(6)
    ]
    # Item multi-componente convergente e cataforico
    q_conv = "Casos em Natal. Internacoes em Natal; calcule a razao."
    treino.append(
        AnotacaoNLU(
            versao="2.0.0",
            id="m_conv",
            familia_id="f_conv",
            entrada=EntradaNLU(pergunta=q_conv, historico=[]),
            componentes=[
                ComponenteNLU(id="c0", trecho=Trecho(fonte="pergunta", inicio=0, fim=14, texto="Casos em Natal"), decisao="executar", depende_de=[]),
                ComponenteNLU(id="c1", trecho=Trecho(fonte="pergunta", inicio=16, fim=36, texto="Internacoes em Natal"), decisao="executar", depende_de=[]),
                ComponenteNLU(id="c2", trecho=Trecho(fonte="pergunta", inicio=38, fim=54, texto="calcule a razao."), decisao="executar", depende_de=["c0", "c1"]),
            ],
            esclarecimento=None,
        )
    )
    q_cat = "Use o critério abaixo: defina dengue"
    treino.append(
        AnotacaoNLU(
            versao="2.0.0",
            id="m_cat",
            familia_id="f_cat",
            entrada=EntradaNLU(pergunta=q_cat, historico=[]),
            componentes=[
                ComponenteNLU(id="c0", trecho=Trecho(fonte="pergunta", inicio=0, fim=21, texto="Use o critério abaixo"), decisao="documental", depende_de=["c1"]),
                ComponenteNLU(id="c1", trecho=Trecho(fonte="pergunta", inicio=23, fim=36, texto="defina dengue"), decisao="documental", depende_de=[]),
            ],
            esclarecimento=None,
        )
    )

    atalhos = auditar_atalhos_lexicais(treino, min_suporte=25, limiar_precisao=0.88)
    assert any(a["ngram"] == "renda_familiar" and a["precisao"] == 1.0 for a in atalhos["atalhos_criticos"])

    bpe = auditar_cobertura_temporal_bpe(treino)
    assert bpe["executar_ddmm_anos_criticos"]["2025"] == 12
    assert "2026" in bpe["executar_ddmm_insuficiente"]

    topo = auditar_topologia_e_conectores(treino)
    assert topo["topologias"]["convergente"] == 1
    assert topo["n_cataforicas_reversas"] == 1

    dev = [
        _item("d0", "fd0", "Renda familiar dos casos", "nao_respondível"),
        _item("d1", "fd1", "Obitos dengue Natal 2025", "executar"),
    ]
    probe = auditar_probe_linear_tfidf(treino, dev, semente=42)
    assert 0.0 <= probe["acc_dev_pct"] <= 100.0


def test_config_v4_e_montar_exemplo_com_data_referencia():
    cfg = json.loads(CONFIG_V4.read_text(encoding="utf-8"))
    validar_config(cfg)
    assert cfg["usar_data_referencia"] is True
    assert cfg["calibrar_temperatura"] is True
    assert cfg["pos_weight_dependencia"] == 1.0
    assert cfg["fallback_por_componente"] is False

    anot = _item("ex_dt", "fam", "Dengue em SP 2026", "executar")
    ex = montar_exemplo(
        anot,
        TokenizerEspacoInicial(),
        limite=128,
        orcamento_tokens=1024,
        data_referencia="2026-08-15",
    )
    alvos_bio = ex["alvos"]["bio"].squeeze(0).tolist()
    # Apenas os tokens correspondentes ao span "Dengue em SP 2026" podem receber B/I (>= 1); [DATA_REF: ...] fica em O (0) ou -100
    assert any(tag >= 1 for tag in alvos_bio)


def test_calibrar_temperatura_decisao_reduz_nll_em_logits_superconfiantes():
    class _ModeloStub(nn.Module):
        def __init__(self, logits: torch.Tensor):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(1))
            self._logits = logits

        def codificar_tokens(self, input_ids, attention_mask, ordem_global):
            return torch.zeros((1, input_ids.shape[1], 4)), attention_mask

        def prever_spans(self, estados, spans):
            return {"decisoes": self._logits}

    # Logit altamente superconfiante errado em 1 de 4 casos favorece T > 1.0 na NLL
    logits = torch.tensor(
        [
            [8.0, 0.0, 0.0, 0.0, 0.0],
            [8.0, 0.0, 0.0, 0.0, 0.0],
            [8.0, 0.0, 0.0, 0.0, 0.0],
            [8.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    alvos = torch.tensor([0, 0, 0, 1], dtype=torch.long)
    ex = {
        "spans": [(1, 2), (2, 3), (3, 4), (4, 5)],
        "tokens": {
            "excesso": False,
            "input_ids": torch.ones((1, 8), dtype=torch.long),
            "attention_mask": torch.ones((1, 8), dtype=torch.long),
            "ordem_global": torch.arange(8).unsqueeze(0),
        },
        "alvos": {"decisoes": alvos},
    }
    temp = _calibrar_temperatura_decisao(_ModeloStub(logits), [ex])
    assert temp > 1.0


def test_dados_v4_e_empacotamento_candidata_contem_datas_referencia(tmp_path):
    assert (DADOS_V4 / "treino_caminho_b.jsonl").is_file()
    assert (DADOS_V4 / "dev_transferencia_b.jsonl").is_file()
    assert (DADOS_V4 / "datas_referencia_por_id.json").is_file()
    assert (DADOS_V4 / "relatorio_generalizacao_v4.json").is_file()

    treino = [json.loads(ln) for ln in (DADOS_V4 / "treino_caminho_b.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    novos_v4 = [it for it in treino if it["id"].startswith("cb_v4_")]
    dev_b = [json.loads(ln) for ln in (DADOS_V4 / "dev_transferencia_b.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert verificar_qualidade_estrutural(novos_v4, dev_b, min_arestas_dev=25) == []
    assert verificar_dados(treino, dev_b, estrito=False, tamanho_dev_esperado=240) == []

    relatorio = json.loads((DADOS_V4 / "relatorio_generalizacao_v4.json").read_text(encoding="utf-8"))
    assert relatorio["bpe_temporal"]["executar_ddmm_insuficiente"] == []
    assert relatorio["bpe_temporal"]["nr_concentracao_ano_max"] <= 0.30
    assert relatorio["topologia_dev"]["topologias"].get("convergente", 0) >= 15
    assert relatorio["topologia_dev"]["n_cataforicas_reversas"] >= 10

    datas_ref = json.loads((DADOS_V4 / "datas_referencia_por_id.json").read_text(encoding="utf-8"))
    assert {_norm(it["id"]) for it in dev_b} <= {_norm(k) for k in datas_ref}

    info = empacotar_braco(
        "candidata",
        tmp_path / "cand_v4.zip",
        dados_dir=DADOS_V4,
        config_path=CONFIG_V4,
    )
    zip_path = Path(info["zip"])
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path) as zf:
        nomes = set(zf.namelist())
        assert "experiments/nlu_caminho_b/dados_etapa5/datas_referencia_por_id.json" in nomes
        assert "config_cb.json" in nomes
        cfg_no_zip = json.loads(zf.read("config_cb.json").decode("utf-8"))
        assert cfg_no_zip["usar_data_referencia"] is True
        assert cfg_no_zip["calibrar_temperatura"] is True
