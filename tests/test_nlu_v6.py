"""Testes unitários e de integração da evolução estrutural v6.0 (generalização NLU)."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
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
    PoliticaSeletivaNLU,
    aplicar_politica_seletiva,
    calcular_distancia_mahalanobis,
    extrair_embedding_pergunta,
)
from epidemai.nlu.modelo_nlu import ModeloNLU
from experiments.dataset_analitico.avaliacao_nlu_unificado import calibrar_politica_seletiva
from experiments.dataset_analitico.ciclo_nlu import (
    _ajustar_mahalanobis_ood,
    _reponderar_ultima_camada_dfr,
)
from experiments.dataset_analitico.treinar_nlu_cli import validar_config
from experiments.dataset_analitico.treino_nlu import (
    _atualizar_pesos_group_dro,
    anexar_tokens_ascii_mahalanobis,
    construir_epoca_estratificada,
    montar_exemplo,
)
from test_tokens_nlu import TokenizerFalso


def _anotacao(uid: str, texto: str, componentes: list[tuple[str, str]]) -> AnotacaoNLU:
    comps: list[ComponenteNLU] = []
    pos = 0
    for idx, (sub, dec) in enumerate(componentes):
        ini = texto.index(sub, pos)
        fim = ini + len(sub)
        pos = fim
        comps.append(
            ComponenteNLU(
                id=f"c{idx}",
                trecho=Trecho(fonte="pergunta", inicio=ini, fim=fim, texto=sub),
                decisao=dec,  # type: ignore[arg-type]
                depende_de=[],
            )
        )
    return AnotacaoNLU(
        versao="2.0.0",
        id=uid,
        familia_id=f"fam_{uid}",
        entrada=EntradaNLU(pergunta=texto, historico=[]),
        componentes=comps,
        esclarecimento=None,
    )


def test_politica_seletiva_preserva_classes_seguras_sem_afetar_legado() -> None:
    pol_legado = PoliticaSeletivaNLU(limiar_confianca=0.8, max_componentes_aceitos=2)
    assert "preservar_classes_seguras_baixa_confianca" not in pol_legado.model_dump(exclude_none=True)

    anot_fe = _anotacao("fe1", "qual receita de bolo", [("qual receita de bolo", "fora_escopo")])
    _, meta_legado = aplicar_politica_seletiva(anot_fe, confianca_cadeia=0.3, politica=pol_legado)
    assert meta_legado["aceito_seletivo"] is False
    assert meta_legado["motivo_roteamento"] == "baixa_confianca"

    pol_segura = PoliticaSeletivaNLU(
        limiar_confianca=0.8,
        max_componentes_aceitos=2,
        tau_mahalanobis=3.0,
        preservar_classes_seguras_baixa_confianca=True,
    )
    assert pol_segura.model_dump(exclude_none=True)["preservar_classes_seguras_baixa_confianca"] is True

    for dec in ("fora_escopo", "nao_respondível", "clarificar"):
        anot = _anotacao(f"ok_{dec}", "consulta teste", [("consulta teste", dec)])
        pred_out, meta = aplicar_politica_seletiva(
            anot, confianca_cadeia=0.3, politica=pol_segura, distancia_mahalanobis=1.0
        )
        assert meta["aceito_seletivo"] is True
        assert meta["motivo_roteamento"] == "aceito"
        assert pred_out.componentes[0].decisao == dec

        _, meta_ood = aplicar_politica_seletiva(
            anot, confianca_cadeia=0.99, politica=pol_segura, distancia_mahalanobis=4.5
        )
        assert meta_ood["aceito_seletivo"] is False
        assert meta_ood["motivo_roteamento"] == "mahalanobis_ood"

    for dec in ("executar", "documental"):
        anot = _anotacao(f"act_{dec}", "consulta teste", [("consulta teste", dec)])
        ajustada, meta = aplicar_politica_seletiva(
            anot, confianca_cadeia=0.3, politica=pol_segura, distancia_mahalanobis=1.0
        )
        assert meta["aceito_seletivo"] is False
        assert meta["motivo_roteamento"] == "baixa_confianca"
        assert ajustada.componentes[0].decisao == "clarificar"

    anot_mista = _anotacao(
        "mista",
        "casos dengue 2024 e receita bolo",
        [("casos dengue 2024", "executar"), ("receita bolo", "fora_escopo")],
    )
    _, meta_mista = aplicar_politica_seletiva(
        anot_mista, confianca_cadeia=0.3, politica=pol_segura, distancia_mahalanobis=1.0
    )
    assert meta_mista["aceito_seletivo"] is False
    assert meta_mista["motivo_roteamento"] == "baixa_confianca"

    anot_excesso = _anotacao(
        "exc",
        "um dois tres",
        [("um", "clarificar"), ("dois", "fora_escopo"), ("tres", "nao_respondível")],
    )
    _, meta_exc = aplicar_politica_seletiva(anot_excesso, confianca_cadeia=0.9, politica=pol_segura)
    assert meta_exc["aceito_seletivo"] is False
    assert meta_exc["motivo_roteamento"] == "excesso_componentes"

    with pytest.raises(ValueError, match="preservar_classes_seguras_baixa_confianca"):
        PoliticaSeletivaNLU(preservar_classes_seguras_baixa_confianca="sim")  # type: ignore[arg-type]


def test_calibrar_politica_seletiva_com_max_comp_4_e_classes_seguras() -> None:
    o1 = _anotacao("o1", "a e b e c", [("a", "executar"), ("b", "executar"), ("c", "executar")])
    p1 = o1
    o2 = _anotacao("o2", "receita bolo", [("receita bolo", "fora_escopo")])
    p2 = o2
    o3 = _anotacao("o3", "troponina uti", [("troponina uti", "nao_respondível")])
    p3 = _anotacao("o3", "troponina uti", [("troponina uti", "executar")])  # execução indevida se conf >= tau

    res = calibrar_politica_seletiva(
        [o1, o2, o3],
        [p1, p2, p3],
        [0.92, 0.35, 0.45],
        risco_maximo_indevidas=0.05,
        candidatos_tau=(0.5, 0.8),
        candidatos_max_comp=(4,),
        criterio_indevidas="estrito",
        preservar_classes_seguras_baixa_confianca=True,
    )
    assert res["criterios_atendidos"] is True
    pol = res["politica_selecionada"]
    assert pol["max_componentes_aceitos"] == 4
    assert pol["preservar_classes_seguras_baixa_confianca"] is True
    assert res["resumo_selecionado"]["aceitos"] == 2
    assert res["resumo_selecionado"]["execucoes_indevidas_aceitos"] == 0


def test_group_dro_nao_colapsa_e_amostragem_estratificada() -> None:
    tok = TokenizerFalso()
    ex_freq = [
        montar_exemplo(
            _anotacao(f"f{i}", "casos dengue 2024", [("casos dengue 2024", "executar")]),
            tok,
            limite=32,
            orcamento_tokens=64,
        )
        for i in range(40)
    ]
    ex_raro = [
        montar_exemplo(
            _anotacao(
                f"r{i}",
                "a b c d",
                [("a", "executar"), ("b", "executar"), ("c", "executar"), ("d", "documental")],
            ),
            tok,
            limite=32,
            orcamento_tokens=64,
        )
        for i in range(2)
    ]
    for ex in ex_raro:
        ex["ouro"] = AnotacaoNLU(
            versao="2.0.0",
            id=ex["ouro"].id,
            familia_id=ex["ouro"].familia_id,
            entrada=ex["ouro"].entrada,
            componentes=[
                ComponenteNLU(id="c0", trecho=ex["ouro"].componentes[0].trecho, decisao="executar", depende_de=[]),
                ComponenteNLU(id="c1", trecho=ex["ouro"].componentes[1].trecho, decisao="executar", depende_de=["c0"]),
                ComponenteNLU(id="c2", trecho=ex["ouro"].componentes[2].trecho, decisao="executar", depende_de=["c0"]),
                ComponenteNLU(id="c3", trecho=ex["ouro"].componentes[3].trecho, decisao="documental", depende_de=["c1", "c2"]),
            ],
            esclarecimento=None,
        )

    estado_dro = {"1c:executar": 0.5, "4c:misto": 0.5}
    for passo in range(200):
        lote = ex_raro if passo % 20 == 0 else ex_freq[:8]
        pesos = _atualizar_pesos_group_dro(lote, [1.0] * len(lote), estado_dro, 0.05)
        assert all(0.25 <= p <= 4.0 for p in pesos)
    assert sum(estado_dro.values()) == pytest.approx(1.0, abs=1e-6)
    assert estado_dro["4c:misto"] >= 0.15

    todos = ex_freq + ex_raro
    epoca_a = construir_epoca_estratificada(todos, alpha=0.5, semente=42)
    epoca_b = construir_epoca_estratificada(todos, alpha=0.5, semente=42)
    assert len(epoca_a) == len(todos)
    assert [e["ouro"].id for e in epoca_a] == [e["ouro"].id for e in epoca_b]
    n_raros_alpha = sum(1 for e in epoca_a if e["ouro"].id.startswith("r"))
    assert n_raros_alpha > len(ex_raro)

    with pytest.raises(ValueError, match="amostragem_grupo_alpha"):
        construir_epoca_estratificada(todos, alpha=0.0, semente=1)


def test_mahalanobis_incluir_ascii_e_dfr_fail_safe() -> None:
    class _EncAscii(nn.Module):
        def __init__(self, dimensao: int = 8) -> None:
            super().__init__()
            self.embedding = nn.Embedding(4096, dimensao)
            self.proj = nn.Linear(dimensao, dimensao)
            self.config = SimpleNamespace(hidden_size=dimensao)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
            h = self.proj(self.embedding(input_ids))
            return (h * attention_mask.unsqueeze(-1),)

    torch.manual_seed(7)
    tok = TokenizerFalso()
    frases = [
        ("critérios definição internação médica", "documental"),
        ("notificações óbitos hospitalização são paulo", "executar"),
        ("prescrição medicação urgência clínica", "fora_escopo"),
        ("prontuário clínico número prontuário", "nao_respondível"),
    ]
    exemplos = [
        montar_exemplo(
            _anotacao(f"m{i}", txt, [(txt, dec)]),
            tok,
            limite=32,
            orcamento_tokens=64,
        )
        for i, (txt, dec) in enumerate(frases)
    ]
    n_anexados = anexar_tokens_ascii_mahalanobis(exemplos, tok, limite=32, orcamento_tokens=64)
    assert n_anexados == 4

    modelo = ModeloNLU(_EncAscii(dimensao=8), dimensao=8, cabecas_v7=True, versao_contrato="2.0.0")
    mah_orig = _ajustar_mahalanobis_ood(modelo, exemplos, shrinkage=0.05, tamanho_lote=2, incluir_ascii=False)
    mah_ascii = _ajustar_mahalanobis_ood(modelo, exemplos, shrinkage=0.05, tamanho_lote=2, incluir_ascii=True)
    assert mah_orig is not None and mah_ascii is not None
    assert mah_ascii["medias"].shape == mah_orig["medias"].shape == (4, 8)
    assert mah_ascii["precisao"].shape == mah_orig["precisao"].shape == (8, 8)

    consulta_ascii = "criterios definicao internacao medica"
    from epidemai.nlu.tokens_nlu import preparar_entrada

    prep_c = preparar_entrada(EntradaNLU(pergunta=consulta_ascii, historico=[]), tok, limite=32, orcamento_tokens=64)
    modelo.eval()
    with torch.no_grad():
        est_c, _ = modelo.codificar_tokens(
            input_ids=prep_c["input_ids"],
            attention_mask=prep_c["attention_mask"],
            ordem_global=prep_c["ordem_global"],
        )
    emb_c = extrair_embedding_pergunta(est_c, prep_c)
    d_orig = calcular_distancia_mahalanobis(emb_c, {k: v.numpy() for k, v in mah_orig.items()})
    d_ascii = calcular_distancia_mahalanobis(emb_c, {k: v.numpy() for k, v in mah_ascii.items()})
    assert d_orig is not None and d_ascii is not None and d_ascii <= d_orig + 1e-4

    # Garante extração de span inteiro pelo BIO sintético para exercitar o gate do DFR
    with torch.no_grad():
        modelo.bio.weight.zero_()
        modelo.bio.bias.copy_(torch.tensor([-4.0, 1.0, 3.0]))

    # DFR fail-safe: preserva pesos ERM quando DFR piora dev_calibracao e mantém demais cabeças intactas
    lim = LimiaresNLU(bio=0.01, decisao=0.01, dependencia=0.5, margem_dependencia=0.0)
    with torch.no_grad():
        modelo.decisao.weight.zero_()
        modelo.decisao.bias.zero_()
    w_antes = modelo.decisao.weight.detach().clone()
    enc_antes = modelo.encoder.proj.weight.detach().clone()
    dev_invertido = [
        montar_exemplo(
            _anotacao(f"inv{i}", txt, [(txt, "executar")]),
            tok,
            limite=32,
            orcamento_tokens=64,
        )
        for i, (txt, _dec) in enumerate(frases[1:3])
    ]
    res_dfr = _reponderar_ultima_camada_dfr(
        modelo,
        exemplos,
        dev_alvo=dev_invertido,
        limiar_ref=lim,
        kwargs_dev={"pesos_perda": {"bio": 1.0, "decisao": 1.0, "dependencia": 1.0}},
        epocas=4,
        l2=0.05,
        tamanho_lote=2,
        semente=42,
    )
    assert res_dfr["executado"] is True
    assert res_dfr["aceito"] is False
    assert torch.allclose(modelo.encoder.proj.weight, enc_antes)
    assert torch.allclose(modelo.decisao.weight, w_antes)

    # Caso onde DFR deve aceitar: forçamos viés errado inicial moderado sobre exemplos coerentes
    with torch.no_grad():
        modelo.decisao.weight.zero_()
        modelo.decisao.bias.copy_(torch.tensor([-0.2, -0.2, 0.4, -0.2, -0.2]))
    res_dfr_melhora = _reponderar_ultima_camada_dfr(
        modelo,
        exemplos,
        dev_alvo=exemplos,
        limiar_ref=lim,
        kwargs_dev={"pesos_perda": {"bio": 1.0, "decisao": 1.0, "dependencia": 1.0}},
        epocas=10,
        l2=0.01,
        tamanho_lote=2,
        semente=42,
    )
    assert res_dfr_melhora["executado"] is True
    assert res_dfr_melhora["aceito"] is True
    assert res_dfr_melhora["dfr_loss"] < res_dfr_melhora["erm_loss"]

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
        "candidatos_limiares": [{"bio": 0.5, "decisao": 0.45, "dependencia": 0.5, "margem_dependencia": 0.0}],
        "amostragem_grupo_alpha": 0.85,
        "dfr_epocas": 3,
        "dfr_l2": 0.2,
        "mahalanobis_incluir_ascii": True,
        "mahalanobis_shrinkage": 0.05,
    }
    validar_config(cfg_base)
    with pytest.raises(ValueError, match="amostragem_grupo_alpha"):
        validar_config({**cfg_base, "amostragem_grupo_alpha": 0.0})
    with pytest.raises(ValueError, match="dfr_epocas"):
        validar_config({**cfg_base, "dfr_epocas": -1})


def test_dados_etapa5_v6_integridade_mcd_probe_e_desconfundimento() -> None:
    dados_dir = Path(__file__).resolve().parents[1] / "experiments" / "nlu_caminho_b" / "dados_etapa5_v6"
    if not dados_dir.is_dir():
        pytest.skip("dados_etapa5_v6 ausente")

    rel = json.loads((dados_dir / "relatorio_generalizacao_v6.json").read_text(encoding="utf-8"))
    assert rel["tamanhos"]["base_v7_preservada"] >= 3700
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
        linhas = [json.loads(ln) for ln in (dados_dir / split_nome).read_text(encoding="utf-8").splitlines() if ln.strip()]
        cf_fams = Counter(x["familia_id"] for x in linhas if "cf_dataref_" in x["familia_id"])
        assert len(cf_fams) == 9, f"{split_nome}: esperado 9 celulas CF, obtido {len(cf_fams)}"
        assert min(cf_fams.values()) >= esperado_min, f"{split_nome}: {cf_fams}"

    treino_rows = [
        json.loads(ln)
        for ln in (dados_dir / "treino_caminho_b.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    nr_sem_periodo = sum(1 for r in treino_rows if r["familia_id"] in ("v6_nr_ortog_sem_periodo", "v6_nr_ortog_sem_local_nem_periodo"))
    assert nr_sem_periodo >= 100
    ascii_por_classe = Counter(
        r["componentes"][0]["decisao"]
        for r in treino_rows
        if r["id"].startswith("cb_trn_v6_")
        and len(r["componentes"]) == 1
        and r["entrada"]["pergunta"].isascii()
    )
    for cls in ("executar", "clarificar", "fora_escopo", "nao_respondível", "documental"):
        assert ascii_por_classe[cls] >= 25, f"poucos exemplos ASCII em {cls}: {ascii_por_classe}"
