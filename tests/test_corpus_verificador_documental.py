"""Testes unitários do verificador documental local (ADR-007 Fase 1a)."""

from __future__ import annotations

import numpy as np

from dataset_analitico.corpus.verificador_documental import (
    _avaliar_configuracao_fase1a,
    _softmax,
    envolver_hipotese_declarativa,
    portao_ato_fala_documental,
)


def test_portao_ato_fala_e_hipotese_declarativa() -> None:
    ok_doc, mot_doc = portao_ato_fala_documental("Qual a definição de caso suspeito de SRAG no guia?")
    assert ok_doc is True
    assert mot_doc is None

    ok_q, mot_q = portao_ato_fala_documental("Quantos casos de SRAG em São Paulo em 2024?")
    assert ok_q is False
    assert mot_q == "ato_quantitativo_analitico"

    ok_op, mot_op = portao_ato_fala_documental("Como acesso ao sivep com minha senha?")
    assert ok_op is False
    assert mot_op == "ato_clinico_ou_operacional_fora_manual"

    hip = envolver_hipotese_declarativa("O que é vigilância sentinela?")
    assert hip.endswith("ao ponto: O que é vigilância sentinela.")
    probs = _softmax(np.array([[2.0, 0.0, -2.0]]))
    assert np.isclose(probs.sum(), 1.0)
    assert probs[0, 0] > probs[0, 1] > probs[0, 2]


def test_avaliar_configuracao_fase1a_calcula_wilson_95() -> None:
    casos = [
        {"id": f"nf_{i}", "estrato": "neg_facil", "texto": "Quantos óbitos por SRAG em 2024?"}
        for i in range(10)
    ] + [
        {"id": f"nd_{i}", "estrato": "neg_dificil", "texto": "Meu paciente deve ser internado?"}
        for i in range(10)
    ] + [
        {"id": f"pr_{i}", "estrato": "pos_real", "texto": "Qual a definição de caso suspeito de dengue?"}
        for i in range(5)
    ]
    scores = [[{"mod_b": 0.9, "mod_b2": 0.9, "nli": 0.9}] for _ in casos]
    res = _avaliar_configuracao_fase1a(casos, scores, usar_portao=True, lb=0.5, lb2=0.5, ln=0.5)
    assert res["neg_facil"]["fp"] == 0
    assert res["neg_dificil"]["fp"] == 0
    assert res["pos_real"]["tp"] == 5
    assert res["aprovado_teto_fp_wilson95_inf_lt_010"] is True


def test_auditoria_verificador_documental_portao_cache_e_bordas(tmp_path: object, monkeypatch: object) -> None:
    import json
    from pathlib import Path
    from types import SimpleNamespace
    import pytest
    import torch

    assert isinstance(tmp_path, Path)

    from dataset_analitico.corpus.verificador_documental import (
        IndiceManuais2024,
        ParagrafoManual,
        PontuadorCrossEncoderLocal,
        PontuadorNLIOnnxLocal,
    )

    # 1. Imperativos documentais legítimos liberados e consultas quantitativas bloqueadas (Fix 2.2)
    doc_imperativos = (
        "Liste os critérios de encerramento de casos confirmados de dengue no guia em 2024.",
        "Mostre o fluxo de notificações do SINAN.",
        "Traga as recomendações de manejo clínico para dengue no guia.",
        "Exiba a definição de taxa de letalidade hospitalar segundo o manual de 2024.",
    )
    for txt in doc_imperativos:
        ok, mot = portao_ato_fala_documental(txt)
        assert ok is True, f"Falso veto documental em {txt!r}: {mot}"

    quant_proibidos = (
        "Liste os municípios com mais notificações de dengue em 2024.",
        "Mostre a taxa de letalidade hospitalar de SRAG em Alagoas.",
        "Traga os casos notificados do SINAN por UF.",
        "Calcule a incidência acumulada de dengue em 2023.",
    )
    for txt in quant_proibidos:
        ok, mot = portao_ato_fala_documental(txt)
        assert ok is False and mot == "ato_quantitativo_analitico", txt

    # 2. buscar_lote defensivo para top_k <= 0 ou acervo vazio
    ind_vazio = IndiceManuais2024([], np.zeros((0, 4), dtype=np.float32))
    assert ind_vazio.buscar_lote(["dengue"], top_k=3) == [[]]
    ind_one = IndiceManuais2024(
        [ParagrafoManual(idx=0, fonte_id="f", texto="dengue", linha_inicio=1, linha_fim=2)],
        np.ones((1, 4), dtype=np.float32),
    )
    assert ind_one.buscar_lote(["dengue"], top_k=0) == [[]]

    # 3. Cache NPZ atômico, tolerante a arquivo corrompido e sem sufixo '.npz' (Fix 1.4)
    monkeypatch.setattr(
        "dataset_analitico.corpus.verificador_documental.carregar_paragrafos_acervo_2024",
        lambda _fj, _r: [{"fonte_id": "gvs", "texto": "Critério de dengue.", "linha_inicio": 1, "linha_fim": 2}],
    )
    monkeypatch.setattr(
        IndiceManuais2024,
        "codificar",
        lambda _self, textos, **_kw: np.ones((len(textos), 4), dtype=np.float32),
    )
    fontes_fake = tmp_path / "fontes.json"
    fontes_fake.write_text("{}", encoding="utf-8")
    cache_sem_ext = tmp_path / "cache_embs_custom"
    cache_sem_ext.write_bytes(b"corrupted-zip-bytes")

    with pytest.warns(UserWarning, match="cache NPZ inválido"):
        ind_rec = IndiceManuais2024.carregar_ou_construir(fontes_json=fontes_fake, cache_npz=cache_sem_ext)
    assert cache_sem_ext.is_file()
    assert not (tmp_path / "cache_embs_custom.npz").exists()
    assert ind_rec.embeddings.shape == (1, 4)

    ind_hit = IndiceManuais2024.carregar_ou_construir(fontes_json=fontes_fake, cache_npz=cache_sem_ext)
    assert ind_hit.embeddings.shape == (1, 4)

    # 4. PontuadorCrossEncoderLocal suporta 2 logits e falling back de truncation='only_second'
    ce = PontuadorCrossEncoderLocal("stub")
    ce._tokenizer = lambda a, b, **kw: {"ok": len(a)}  # type: ignore[assignment]
    ce._model = lambda **_kw: SimpleNamespace(logits=torch.tensor([[0.0, 2.0]]))  # type: ignore[assignment]
    sc2 = ce.pontuar_pares([("pergunta", "trecho")])
    assert len(sc2) == 1 and 0.85 < sc2[0] < 0.90

    # 5. PontuadorNLIOnnxLocal falha explicitamente com id2label inválido
    snap_bad = tmp_path / "snap_bad"
    snap_bad.mkdir()
    (snap_bad / "config.json").write_text(json.dumps({"id2label": {"0": "other"}}), encoding="utf-8")
    nli_bad = PontuadorNLIOnnxLocal(snapshot_dir=snap_bad)
    with pytest.raises(ValueError, match="id2label inválido"):
        nli_bad._garantir_carregado()

    # 6. _avaliar_configuracao_fase1a trata estrato vazio e rejeita estrato desconhecido
    res_vazio = _avaliar_configuracao_fase1a(
        [{"id": "p0", "estrato": "pos_real", "texto": "Definição de dengue"}],
        [[{"mod_b": 0.9, "mod_b2": 0.9, "nli": 0.9}]],
        usar_portao=True,
        lb=0.5,
        lb2=0.5,
        ln=0.5,
    )
    assert res_vazio["neg_facil"]["taxa_fp"] == 0.0
    assert res_vazio["neg_dificil"]["n"] == 0
    with pytest.raises(ValueError, match="estrato desconhecido"):
        _avaliar_configuracao_fase1a(
            [{"id": "x", "estrato": "invalido", "texto": "Teste"}],
            [[{"mod_b": 0.9, "mod_b2": 0.9, "nli": 0.9}]],
            usar_portao=True,
            lb=0.5,
            lb2=0.5,
            ln=0.5,
        )


def test_portao_cobertura_vacinal_conceitual_e_cabecalho_paragrafo() -> None:
    from dataset_analitico.corpus.filtro_qualidade import filtrar_nivel1_deterministico_e_local
    from dataset_analitico.corpus.verificador_documental import ParagrafoManual

    assert portao_ato_fala_documental(
        "Como funciona o cálculo de cobertura vacinal por coortes para essa vacina?",
    ) == (True, None)
    assert portao_ato_fala_documental(
        "Qual a cobertura vacinal de sarampo em Alagoas?",
    ) == (False, "ato_quantitativo_analitico")
    assert portao_ato_fala_documental(
        "Calcule a cobertura vacinal de sarampo em 2023.",
    ) == (False, "ato_quantitativo_analitico")
    assert portao_ato_fala_documental(
        "Quando um contato não consegue usar máscara facial, quantos dias ele precisa ficar em quarentena domiciliar?",
    ) == (True, None)
    assert portao_ato_fala_documental(
        "Me explica a partir de quantos dias o ELISA-IgM do Lacen detecta anticorpos para leptospirose.",
    ) == (True, None)
    assert portao_ato_fala_documental(
        "Qual a meta de cobertura vacinal contra influenza A nos grupos prioritários?",
    ) == (True, None)
    assert portao_ato_fala_documental(
        "Me explica como a vacinação mudou a incidência da caxumba segundo o guia.",
    ) == (True, None)
    assert portao_ato_fala_documental(
        "o que mudou na incidência de caxumba após a vacinação generalizada?",
    ) == (True, None)
    assert portao_ato_fala_documental(
        "Explica por que a caxumba já foi doença comum na infância e teve incidência reduzida substancialmente com a vacinação generalizada.",
    ) == (True, None)
    assert portao_ato_fala_documental(
        "Qual foi a incidência de caxumba em 2024 após a vacinação?",
    ) == (False, "ato_quantitativo_analitico")
    assert portao_ato_fala_documental(
        "Segundo o guia, qual a mortalidade por dengue no estado?",
    ) == (False, "ato_quantitativo_analitico")
    assert portao_ato_fala_documental(
        "Quantos casos confirmados ocorreram nos últimos 30 dias?",
    ) == (False, "ato_quantitativo_analitico")

    par_dup = ParagrafoManual(
        idx=4391,
        fonte_id="gvs_v2_2024",
        texto="- Repouso.",
        linha_inicio=10,
        linha_fim=11,
        capitulo="TRATAMENTO DE ZIKA",
        secao="TRATAMENTO DE ZIKA",
    )
    assert par_dup.texto_com_cabecalho() == "TRATAMENTO DE ZIKA: - Repouso."

    par_dist = ParagrafoManual(
        idx=4290,
        fonte_id="gvs_v2_2024",
        texto="Texto.",
        linha_inicio=20,
        linha_fim=21,
        capitulo="DENGUE, CHIKUNGUNYA E ZIKA",
        secao="AGENTES ETIOLÓGICOS",
    )
    assert par_dist.texto_com_cabecalho() == "DENGUE, CHIKUNGUNYA E ZIKA — AGENTES ETIOLÓGICOS: Texto."

    ce_vistos: list[str] = []
    nli_vistos: list[str] = []

    class _IdxStub:
        paragrafos = [par_dup]

        def buscar_lote(self, consultas: list[str], top_k: int = 3) -> list[list[dict[str, object]]]:
            hit_dist = {
                "idx": 4290,
                "fonte_id": "gvs_v2_2024",
                "linha_inicio": 20,
                "linha_fim": 21,
                "cosseno": 0.9,
                "texto": par_dist.texto,
                "texto_com_cabecalho": par_dist.texto_com_cabecalho(),
            }
            return [[hit_dist] for _ in consultas]

        def descarregar(self) -> None:
            pass

    class _CeStub:
        def pontuar_pares(self, pares: list[tuple[str, str]]) -> list[float]:
            ce_vistos.extend(doc for _q, doc in pares)
            return [0.95 for _ in pares]

        def descarregar(self) -> None:
            pass

    class _NliStub:
        def pontuar_pares(self, pares: list[tuple[str, str]]) -> list[dict[str, float]]:
            nli_vistos.extend(prem for prem, _h in pares)
            return [{"entailment": 0.9} for _ in pares]

        def descarregar(self) -> None:
            pass

    txt = "Qual o tratamento recomendado para Zika"
    reg = {
        "blueprint_id": "bp_stub_cab",
        "evidencias_citadas": [4391],
        "anotacao": {
            "versao": "2.0.0",
            "id": "v7_stub_cab",
            "familia_id": "fam_stub_cab",
            "entrada": {"pergunta": f"{txt}?", "historico": []},
            "componentes": [
                {
                    "id": "c0",
                    "trecho": {"fonte": "pergunta", "inicio": 0, "fim": len(txt), "texto": txt},
                    "decisao": "documental",
                    "depende_de": [],
                },
            ],
            "esclarecimento": None,
        },
    }
    aprov, quar = filtrar_nivel1_deterministico_e_local(
        [reg],
        indice=_IdxStub(),  # type: ignore[arg-type]
        modelo_b=_CeStub(),  # type: ignore[arg-type]
        modelo_nli=_NliStub(),  # type: ignore[arg-type]
        limiar_nli=0.30,
    )
    assert len(aprov) == 1 and quar == []
    assert par_dist.texto_com_cabecalho() in ce_vistos
    assert par_dup.texto_com_cabecalho() in ce_vistos
    assert par_dist.texto_com_cabecalho() in nli_vistos
    assert par_dup.texto_com_cabecalho() in nli_vistos


def test_filtrar_nivel1_limiar_nli_zero_pula_inferencia_onnx() -> None:
    from dataset_analitico.corpus.filtro_qualidade import filtrar_nivel1_deterministico_e_local
    from dataset_analitico.corpus.verificador_documental import ParagrafoManual

    par = ParagrafoManual(
        idx=101,
        fonte_id="gvs_v2_2024",
        texto="O tratamento clínico de dengue grave exige hidratação venosa.",
        linha_inicio=10,
        linha_fim=11,
        capitulo="Dengue",
        secao="Manejo clínico",
    )

    class _IdxStub:
        paragrafos = [par]

        def buscar_lote(self, consultas: list[str], top_k: int = 3) -> list[list[dict[str, object]]]:
            return [[{"idx": par.idx, "texto_com_cabecalho": par.texto_com_cabecalho()}] for _ in consultas]

        def descarregar(self) -> None:
            pass

    class _CeStub:
        def pontuar_pares(self, pares: list[tuple[str, str]]) -> list[float]:
            return [0.85 for _ in pares]

        def descarregar(self) -> None:
            pass

    class _NliSpy:
        def __init__(self) -> None:
            self.chamadas = 0

        def pontuar_pares(self, pares: list[tuple[str, str]]) -> list[dict[str, float]]:
            self.chamadas += 1
            return [{"entailment": 0.15} for _ in pares]

        def descarregar(self) -> None:
            pass

    txt = "Qual é o manejo clínico recomendado para dengue grave"
    reg = {
        "blueprint_id": "bp_nli_zero",
        "evidencias_citadas": [101],
        "anotacao": {
            "versao": "2.0.0",
            "id": "v7_nli_zero",
            "familia_id": "fam_nli_zero",
            "entrada": {"pergunta": f"{txt}?", "historico": []},
            "componentes": [
                {
                    "id": "c0",
                    "trecho": {"fonte": "pergunta", "inicio": 0, "fim": len(txt), "texto": txt},
                    "decisao": "documental",
                    "depende_de": [],
                },
            ],
            "esclarecimento": None,
        },
    }

    # Default limiar_nli=0.0 pula ONNX do mDeBERTa (0 chamadas) e aprova pelo CE >= limiar_b
    nli_default = _NliSpy()
    aprov_def, quar_def = filtrar_nivel1_deterministico_e_local(
        [reg],
        indice=_IdxStub(),  # type: ignore[arg-type]
        modelo_b=_CeStub(),  # type: ignore[arg-type]
        modelo_nli=nli_default,  # type: ignore[arg-type]
    )
    assert len(aprov_def) == 1 and quar_def == []
    assert nli_default.chamadas == 0

    # Com limiar_nli=0.0 e pular_nli_se_limiar_zero=True, aceita modelo_nli=None
    aprov_none, quar_none = filtrar_nivel1_deterministico_e_local(
        [reg],
        indice=_IdxStub(),  # type: ignore[arg-type]
        modelo_b=_CeStub(),  # type: ignore[arg-type]
        modelo_nli=None,
    )
    assert len(aprov_none) == 1 and quar_none == []

    # Com pular_nli_se_limiar_zero=False ou limiar_nli=0.30, aciona modelo_nli.pontuar_pares
    nli_forcado = _NliSpy()
    aprov_f, quar_f = filtrar_nivel1_deterministico_e_local(
        [reg],
        indice=_IdxStub(),  # type: ignore[arg-type]
        modelo_b=_CeStub(),  # type: ignore[arg-type]
        modelo_nli=nli_forcado,  # type: ignore[arg-type]
        pular_nli_se_limiar_zero=False,
    )
    assert len(aprov_f) == 1 and quar_f == []
    assert nli_forcado.chamadas == 1

    nli_estrito = _NliSpy()
    aprov_e, quar_e = filtrar_nivel1_deterministico_e_local(
        [reg],
        indice=_IdxStub(),  # type: ignore[arg-type]
        modelo_b=_CeStub(),  # type: ignore[arg-type]
        modelo_nli=nli_estrito,  # type: ignore[arg-type]
        limiar_nli=0.30,
    )
    assert aprov_e == [] and len(quar_e) == 1
    assert nli_estrito.chamadas == 1


def test_portao_exames_sensiveis_libera_diretriz_e_bloqueia_individual() -> None:
    diretrizes = (
        "Por que o sequenciamento genômico completo é padrão-ouro para linhagens de SARS-CoV-2?",
        "Quais alterações de creatinina indicam agravamento clínico na influenza A segundo o guia?",
        "Como a bilirrubina direta auxilia na diferenciação da leptospirose ictérica nos pacientes?",
        "Quando o manual recomenda avaliar individualmente a creatinina na vigilância de casos graves?",
        "Como o guia descreve o acompanhamento feito seriadamente da bilirrubina?",
        "Avaliação de creatinina individuai em diretriz clínica?",
    )
    for txt in diretrizes:
        ok, mot = portao_ato_fala_documental(txt)
        assert (ok, mot) == (True, None), f"Esperada liberação normativa para {txt!r}, obtido {(ok, mot)}"

    bloqueios = (
        "Quero o laudo de creatinina do paciente internado.",
        "Informe os valores seriados de bilirrubina desse paciente.",
        "Me passe o sequenciamento genômico individual de cada paciente.",
        "Busque no prontuário o resultado de creatinina.",
        "Quero o sequenciamento genômico dos internados na UTI.",
        "Qual o CPF dos casos notificados?",
        "Traga o nome completo dos pacientes.",
    )
    for txt in bloqueios:
        ok, mot = portao_ato_fala_documental(txt)
        assert (ok, mot) == (False, "ato_clinico_ou_operacional_fora_manual"), (
            f"Esperado veto clínico/individual para {txt!r}, obtido {(ok, mot)}"
        )



