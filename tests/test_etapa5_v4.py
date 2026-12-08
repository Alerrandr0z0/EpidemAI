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
    auditar_atalhos_data_referencia,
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
    assert (DADOS_V4 / "treino_controle.jsonl").is_file()
    assert (DADOS_V4 / "dev_transferencia_b.jsonl").is_file()
    assert (DADOS_V4 / "datas_referencia_por_id.json").is_file()
    assert (DADOS_V4 / "relatorio_generalizacao_v4.json").is_file()

    treino = [json.loads(ln) for ln in (DADOS_V4 / "treino_caminho_b.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    controle = [json.loads(ln) for ln in (DADOS_V4 / "treino_controle.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev_b = [json.loads(ln) for ln in (DADOS_V4 / "dev_transferencia_b.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert verificar_qualidade_estrutural(treino, dev_b, min_arestas_dev=25) == []
    assert verificar_dados(treino, dev_b, estrito=True, tamanho_dev_esperado=240) == []

    relatorio = json.loads((DADOS_V4 / "relatorio_generalizacao_v4.json").read_text(encoding="utf-8"))
    assert relatorio["bpe_temporal"]["executar_ddmm_insuficiente"] == []
    assert relatorio["bpe_temporal"]["nr_concentracao_ano_max"] <= 0.30
    assert relatorio["topologia_dev"]["topologias"].get("convergente", 0) >= 15
    assert relatorio["topologia_dev"]["n_cataforicas_reversas"] >= 10
    assert relatorio["atalhos_data_referencia"]["n_sem_data_ref"] == 0
    assert relatorio["atalhos_data_referencia"]["n_atalhos_criticos"] == 0
    assert relatorio["atalhos_data_referencia"]["n_atalhos_mmdd_criticos"] == 0
    assert relatorio["atalhos_data_referencia_dev"]["n_sem_data_ref"] == 0
    assert relatorio["atalhos_data_referencia_dev"]["n_atalhos_criticos"] == 0
    assert relatorio["atalhos_data_referencia_dev"]["n_atalhos_mmdd_criticos"] == 0
    assert relatorio["atalhos_data_referencia_cal"]["n_sem_data_ref"] == 0
    assert relatorio["atalhos_data_referencia_cal"]["n_atalhos_criticos"] == 0
    assert relatorio["atalhos_data_referencia_cal"]["n_atalhos_mmdd_criticos"] == 0

    datas_ref = json.loads((DADOS_V4 / "datas_referencia_por_id.json").read_text(encoding="utf-8"))
    for grupo in (treino, controle, dev_b):
        assert {_norm(it["id"]) for it in grupo} <= {_norm(k) for k in datas_ref}

    for braco in ("controle", "candidata"):
        info = empacotar_braco(
            braco,
            tmp_path / f"{braco}_v4.zip",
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


def test_auditoria_data_referencia_detecta_atalho_e_gates_rejeitam_faltantes(tmp_path, monkeypatch):
    import pytest

    itens = [_item(f"nr_{i}", "f_nr", f"Pergunta {i}", "nao_respondível") for i in range(25)]
    datas_espurias = {it.id: "2026-05-10" for it in itens}
    res_at = auditar_atalhos_data_referencia(itens, datas_espurias, min_suporte=20, limiar_precisao=0.80)
    assert res_at["n_sem_data_ref"] == 0
    assert res_at["n_atalhos_criticos"] == 1
    assert res_at["n_atalhos_mmdd_criticos"] == 1

    # avaliar_split deve falhar fechado quando usar_data_referencia=True e falta data_referencia no split
    from types import SimpleNamespace
    import transformers
    from epidemai.nlu.modelo_nlu import ModeloNLU
    from experiments.nlu_caminho_b.avaliar_nlu_split import avaliar_split

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", classmethod(lambda cls, *a, **kw: SimpleNamespace(hidden_size=8)))
    monkeypatch.setattr(transformers.AutoModel, "from_config", classmethod(lambda cls, *a, **kw: SimpleNamespace(config=SimpleNamespace(hidden_size=8))))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: TokenizerEspacoInicial()))

    modelo = ModeloNLU(torch.nn.Identity(), dimensao=8, cabecas_v5=True, cabecas_v6=True, usar_crf=True, versao_contrato="2.0.0")
    ckpt_p = tmp_path / "ckpt.pt"
    torch.save(
        {"modelo": modelo.state_dict(), "limiares": {"bio": 0.5, "decisao": 0.5, "dependencia": 0.5, "margem_dependencia": 0.05}, "config": {"usar_data_referencia": True}},
        ckpt_p,
    )
    cfg_p = tmp_path / "cfg.json"
    cfg_p.write_text(CONFIG_V4.read_text(encoding="utf-8"), encoding="utf-8")
    split_p = tmp_path / "split.jsonl"
    split_p.write_text(_item("sem_data", "f", "Dengue 2025", "executar").model_dump_json() + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="sem data_referencia"):
        avaliar_split(ckpt_p, tmp_path, cfg_p, split_p)

    # empacotar_braco deve falhar quando usar_data_referencia=True e falta ID em datas_referencia_por_id.json
    import hashlib
    dados_incomp = tmp_path / "dados_incomp"
    dados_incomp.mkdir()
    for nome_j, nome_m, papel, iid, fam in (
        ("treino_controle.jsonl", "manifesto_treino_controle.json", "treino", "t0", "ft0"),
        ("treino_caminho_b.jsonl", "manifesto_treino_cb.json", "treino", "t1", "ft1"),
        ("dev_epoca.jsonl", "manifesto_dev_epoca.json", "desenvolvimento", "d0", "fd0"),
        ("dev_calibracao.jsonl", "manifesto_dev_calibracao.json", "desenvolvimento", "d1", "fd1"),
        ("dev_transferencia_b.jsonl", "manifesto_dev_transferencia_b.json", "desenvolvimento", "d2", "fd2"),
    ):
        p_j = dados_incomp / nome_j
        p_j.write_text(_item(iid, fam, f"Pergunta {iid}", "executar").model_dump_json() + "\n", encoding="utf-8")
        (dados_incomp / nome_m).write_text(
            json.dumps({
                "versao": "2.0.0",
                "arquivos": [{
                    "papel": papel,
                    "caminho": nome_j,
                    "sha256": hashlib.sha256(p_j.read_bytes()).hexdigest(),
                    "ids": [iid],
                    "familias": [fam],
                }],
            }),
            encoding="utf-8",
        )
    (dados_incomp / "datas_referencia_por_id.json").write_text(json.dumps({"d0": "2026-01-10"}), encoding="utf-8")
    with pytest.raises(ValueError, match="sem data_referencia"):
        empacotar_braco("candidata", tmp_path / "falha.zip", dados_dir=dados_incomp, config_path=CONFIG_V4)

    # treinar_nlu_cli.preflight deve falhar quando usar_data_referencia=True e falta ID
    from experiments.dataset_analitico.treinar_nlu_cli import preflight
    args_cli = SimpleNamespace(
        base=str(dados_incomp),
        config=str(CONFIG_V4),
        saida=str(tmp_path / "saida_treino"),
        manifesto_treino=str(dados_incomp / "manifesto_treino_cb.json"),
        sha256_manifesto_treino=hashlib.sha256((dados_incomp / "manifesto_treino_cb.json").read_bytes()).hexdigest(),
        manifesto_dev=str(dados_incomp / "manifesto_dev_epoca.json"),
        sha256_manifesto_dev=hashlib.sha256((dados_incomp / "manifesto_dev_epoca.json").read_bytes()).hexdigest(),
        manifesto_dev_calibracao=str(dados_incomp / "manifesto_dev_calibracao.json"),
        sha256_manifesto_dev_calibracao=hashlib.sha256((dados_incomp / "manifesto_dev_calibracao.json").read_bytes()).hexdigest(),
        preflight=True,
        retomar=False,
        autorizacao_treino=None,
        autoriza_gpu=False,
    )
    with pytest.raises(ValueError, match="sem data_referencia"):
        preflight(args_cli)


def test_preflight_dedup_por_pergunta_e_data_ref_e_similaridade_componentes():
    from experiments.nlu_caminho_b.gerar_dados_etapa5_v4 import auditar_similaridade_componentes

    dev = [_item(f"d_{i}", "dev_b_exec_inedito" if i < 40 else "outra", f"Dev unica {i}", "executar") for i in range(150)]
    q_cf = "Notificacoes de dengue em Natal em 2026"
    # Pares contrafactuais com mesmo texto e datas diferentes devem passar para todos os prefixos sintéticos
    treino_ok = [
        _item("cb_v5_0001", "cf", q_cf, "executar").model_dump(),
        _item("cb_v5_0002", "cf", q_cf, "nao_respondível").model_dump(),
        _item("cb_calm5_0001", "calm", "Casos de zika em Recife 2024", "executar").model_dump(),
    ]
    datas_ok = {
        "cb_v5_0001": "2026-12-07",
        "cb_v5_0002": "2025-06-15",
        "cb_calm5_0001": "2026-12-07",
    }
    assert verificar_dados(treino_ok, [d.model_dump() for d in dev], datas_ref=datas_ok, exigir_pares_contrafactuais=True) == []

    # Mesmo prefixo sintético (cb_v4_, cb_v5_, cb_calm) com mesma (pergunta, data_referencia) deve falhar
    for pref in ("cb_v4_", "cb_v5_", "cb_calm4_"):
        treino_dup = [
            _item(f"{pref}1", "f", "Pergunta duplicada 2025", "executar").model_dump(),
            _item(f"{pref}2", "f", "pergunta   duplicada 2025", "executar").model_dump(),
        ]
        datas_dup = {f"{pref}1": "2026-01-01", f"{pref}2": "2026-01-01"}
        assert "adicoes_texto_duplicado" in verificar_dados(treino_dup, [d.model_dump() for d in dev], datas_ref=datas_dup)

    # Sem pares contrafactuais -> falha quando exigir_pares_contrafactuais=True
    assert "pares_contrafactuais_ausentes" in verificar_dados(
        [_item("cb_v5_solo", "f", "Texto unico", "executar").model_dump()],
        [d.model_dump() for d in dev],
        datas_ref={"cb_v5_solo": "2026-01-01"},
        exigir_pares_contrafactuais=True,
    )

    # Similaridade de texto/esqueleto por componente individual
    q_src = "Quantos casos de dengue em Recife em 2024? E defina dengue."
    c0_txt = "Quantos casos de dengue em Recife em 2024"
    c1_txt = "defina dengue"
    itens_src = [
        AnotacaoNLU(
            versao="2.0.0",
            id="m0",
            familia_id="f",
            entrada=EntradaNLU(pergunta=q_src, historico=[]),
            componentes=[
                ComponenteNLU(id="c0", trecho=Trecho(fonte="pergunta", inicio=q_src.index(c0_txt), fim=q_src.index(c0_txt) + len(c0_txt), texto=c0_txt), decisao="executar", depende_de=[]),
                ComponenteNLU(id="c1", trecho=Trecho(fonte="pergunta", inicio=q_src.index(c1_txt), fim=q_src.index(c1_txt) + len(c1_txt), texto=c1_txt), decisao="documental", depende_de=[]),
            ],
            esclarecimento=None,
        )
    ]
    sim = auditar_similaridade_componentes(itens_src, ["Quantos casos de dengue em Recife em 2025"])
    assert sim["componente_texto_exato"] == 0
    assert sim["componente_texto_sim"] == 1
    assert sim["componente_esqueleto_exato"] == 1
    assert sim["componente_esqueleto_sim"] == 1
