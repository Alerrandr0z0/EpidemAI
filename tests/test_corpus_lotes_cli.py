"""Testes unitários da CLI unificada de lotes e Round-Trip (corpus.lotes_cli)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dataset_analitico.corpus import lotes_cli
from dataset_analitico.corpus.planejador_blueprints import (
    BlueprintComponenteV7,
    BlueprintExemploV7,
)


def _bp_fora_escopo(
    bid: str,
    *,
    papel: str = "dev_interno",
    par_minimo_id: str | None = None,
) -> BlueprintExemploV7:
    comp = BlueprintComponenteV7(
        id="c0",
        decisao="fora_escopo",
        depende_de=[],
        ordem_discurso=0,
        tem_anafora=False,
        slots={
            "decisao": "fora_escopo",
            "densidade_slots": "minima",
            "motivo_fora_escopo": "suporte_ti_acesso",
            "familia_ood": "infra_operacional_sistema",
            "distancia_ood": "dominio_externo",
            "ano_referencia": 2023,
            "cenario_canonico_id": "fora|suporte_ti_acesso",
        },
    )
    return BlueprintExemploV7(
        blueprint_id=bid,
        papel=papel,
        familia_id=f"fam_{bid}",
        raiz_id=f"raiz_{bid}",
        template_id="tpl_sintetico_cli",
        cenario_canonico_id="fora|suporte_ti_acesso",
        decisao_indice="fora_escopo",
        aridade=1,
        topologia="unico",
        estilo="formal_gestor",
        canal="painel",
        densidade_slots="minima",
        data_referencia="2023-10-15",
        tem_preambulo=False,
        tem_historico=False,
        modo_relacao=None,
        eh_ordem_reversa=False,
        par_minimo_id=par_minimo_id,
        origem_dado="sintetico_teste",
        componentes=[comp],
    )


def _resposta_valida(bid: str, texto: str) -> dict[str, Any]:
    return {
        "blueprint_id": bid,
        "historico": [],
        "pergunta_marcada": f"[[c0|{texto}]]?",
        "evidencias_citadas": [],
    }


def test_exportar_por_lote_e_selecao_por_ids_append_only(tmp_path: Path) -> None:
    bps = [
        _bp_fora_escopo("bp_dev_interno_00000", par_minimo_id="pm_1"),
        _bp_fora_escopo("bp_dev_interno_00001"),
        _bp_fora_escopo("bp_dev_interno_00002", par_minimo_id="pm_1"),
    ]

    prompt_path, meta_path = lotes_cli.exportar_prompt_lote(
        papel="dev_interno",
        idx_lote=0,
        tentativa=1,
        tamanho_lote=2,
        saida_dir=tmp_path,
        blueprints=bps,
    )
    assert prompt_path.name == "dev_interno_prompt_lote_0_t1.txt"
    assert meta_path.name == "dev_interno_prompt_lote_0_t1.meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["papel"] == "dev_interno"
    assert meta["idx_lote"] == 0
    assert meta["tentativa"] == 1
    assert set(meta["blueprint_ids"]) == {"bp_dev_interno_00000", "bp_dev_interno_00002"}

    # Append-only proíbe sobrescrever a mesma tentativa
    with pytest.raises(FileExistsError):
        lotes_cli.exportar_prompt_lote(
            papel="dev_interno",
            idx_lote=0,
            tentativa=1,
            tamanho_lote=2,
            saida_dir=tmp_path,
            blueprints=bps,
        )

    # Seleção multi-lote por --ids sem --lote expande o par mínimo vinculado
    sel_prompt, sel_meta = lotes_cli.exportar_prompt_lote(
        papel="dev_interno",
        ids_csv="bp_dev_interno_00000",
        tentativa=1,
        saida_dir=tmp_path,
        blueprints=bps,
    )
    assert sel_prompt.name == "dev_interno_prompt_selecao_t1.txt"
    sel_meta_obj = json.loads(sel_meta.read_text(encoding="utf-8"))
    assert sel_meta_obj["idx_lote"] is None
    assert sel_meta_obj["blueprint_ids"] == ["bp_dev_interno_00000", "bp_dev_interno_00002"]

    with pytest.raises(ValueError, match="--lote"):
        lotes_cli.exportar_prompt_lote(papel="dev_interno", tentativa=1, saida_dir=tmp_path, blueprints=bps)


def test_processar_fail_closed_e_ciclo_round_trip(tmp_path: Path) -> None:
    bps = [
        _bp_fora_escopo("bp_dev_interno_00000"),
        _bp_fora_escopo("bp_dev_interno_00001"),
    ]
    prompt_path, meta_path = lotes_cli.exportar_prompt_lote(
        papel="dev_interno",
        idx_lote=0,
        tentativa=1,
        tamanho_lote=2,
        saida_dir=tmp_path,
        blueprints=bps,
    )
    respostas_path = tmp_path / "respostas.json"
    respostas_path.write_text(
        json.dumps(
            {
                "itens": [
                    _resposta_valida("bp_dev_interno_00000", "Requisita-se desbloqueio da senha de acesso ao portal"),
                    _resposta_valida("bp_dev_interno_00001", "Suporte técnico para redefinir permissões de usuário"),
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 1. Falha se metadados divergirem (ex.: papel errado)
    with pytest.raises(ValueError, match="METADADOS_DIVERGENTES"):
        lotes_cli.processar_retorno_lote(
            papel="treino",
            idx_lote=0,
            caminho_respostas=respostas_path,
            caminho_meta=meta_path,
            tentativa=1,
            worker_id="w1",
            caminho_cache=tmp_path / "cache.jsonl",
            auditoria_dir=tmp_path,
            tamanho_lote=2,
            blueprints=bps,
        )

    # 2. Falha se arquivo de prompt .txt tiver sido adulterado
    txt_original = prompt_path.read_text(encoding="utf-8")
    prompt_path.write_text(txt_original + "\nALTERADO", encoding="utf-8")
    with pytest.raises(ValueError, match="PROMPT_TXT_ALTERADO"):
        lotes_cli.processar_retorno_lote(
            papel="dev_interno",
            idx_lote=0,
            caminho_respostas=respostas_path,
            caminho_meta=meta_path,
            tentativa=1,
            worker_id="w1",
            caminho_cache=tmp_path / "cache.jsonl",
            auditoria_dir=tmp_path,
            tamanho_lote=2,
            blueprints=bps,
        )
    prompt_path.write_text(txt_original, encoding="utf-8")

    # 3. Falha se spec_hash do blueprint divergir
    bp_mutado = _bp_fora_escopo("bp_dev_interno_00000")
    bp_mutado.componentes[0].slots["ano_referencia"] = 2022
    bps_alterados = [bp_mutado, _bp_fora_escopo("bp_dev_interno_00001")]
    with pytest.raises(ValueError, match="SPEC_HASH_OBSOLETO_NO_PROMPT"):
        lotes_cli.processar_retorno_lote(
            papel="dev_interno",
            idx_lote=0,
            caminho_respostas=respostas_path,
            caminho_meta=meta_path,
            tentativa=1,
            worker_id="w1",
            caminho_cache=tmp_path / "cache.jsonl",
            auditoria_dir=tmp_path,
            tamanho_lote=2,
            blueprints=bps_alterados,
        )

    # 4. Caminho feliz: processa, grava auditoria e salva no cache JSONL
    cache_path = tmp_path / "cache_dev_interno.jsonl"
    aud = lotes_cli.processar_retorno_lote(
        papel="dev_interno",
        idx_lote=0,
        caminho_respostas=respostas_path,
        caminho_meta=meta_path,
        tentativa=1,
        worker_id="w1",
        caminho_cache=cache_path,
        model_id="gemini-4-hydrogen-low",
        auditoria_dir=tmp_path,
        tamanho_lote=2,
        blueprints=bps,
    )
    assert aud["n_aprovados"] == 2
    assert aud["passou_gate_1a_passada"] is True
    assert cache_path.is_file()

    # 5. Falha ao tentar auditar novamente a mesma tentativa
    with pytest.raises(FileExistsError, match="TENTATIVA_JA_AUDITADA"):
        lotes_cli.processar_retorno_lote(
            papel="dev_interno",
            idx_lote=0,
            caminho_respostas=respostas_path,
            caminho_meta=meta_path,
            tentativa=1,
            worker_id="w1",
            caminho_cache=cache_path,
            model_id="gemini-4-hydrogen-low",
            auditoria_dir=tmp_path,
            tamanho_lote=2,
            blueprints=bps,
        )

    # 6. exportar-rt falha quando modelo não possui itens no cache
    with pytest.raises(ValueError, match="Nenhum registro válido"):
        lotes_cli.exportar_prompt_round_trip(
            papel="dev_interno",
            caminho_saida_prompt=tmp_path / "rt_vazio.txt",
            caminho_cache=cache_path,
            model_id="outro-modelo",
            blueprints=bps,
        )

    # 7. exportar-rt gera prompt cego e auditar-rt mescla múltiplos arquivos com proveniência
    rt_prompt = lotes_cli.exportar_prompt_round_trip(
        papel="dev_interno",
        caminho_saida_prompt=tmp_path / "rt_prompt.txt",
        caminho_cache=cache_path,
        model_id="gemini-4-hydrogen-low",
        blueprints=bps,
    )
    rt_txt = rt_prompt.read_text(encoding="utf-8")
    assert "ITENS:" in rt_txt
    assert "v7_bp_dev_interno_00000" in rt_txt

    julg_a = tmp_path / "julg_a.json"
    julg_b = tmp_path / "julg_b.json"
    julg_a.write_text(
        json.dumps(
            {
                "julgamentos": [
                    {
                        "id": "v7_bp_dev_interno_00000",
                        "componentes": [{"id": "c0", "decisao": "fora_escopo", "depende_de": []}],
                    },
                ],
            },
        ),
        encoding="utf-8",
    )
    julg_b.write_text(
        json.dumps(
            [
                {
                    "id": "v7_bp_dev_interno_00001",
                    "componentes": [{"id": "c0", "decisao": "fora_escopo", "depende_de": []}],
                },
            ],
        ),
        encoding="utf-8",
    )
    saida_rt = tmp_path / "resumo_rt.json"
    resumo = lotes_cli.auditar_round_trip(
        papel="dev_interno",
        caminhos_julgamentos=[julg_a, julg_b],
        caminho_cache=cache_path,
        model_id="gemini-4-hydrogen-low",
        judge_model_id="gemini-4-neon-low",
        proveniencia_tier2="tier2_provisorio_intra_familia",
        caminho_saida=saida_rt,
        blueprints=bps,
    )
    assert saida_rt.is_file()
    assert resumo["n_itens"] == 2
    assert resumo["taxa_decisao"] == 1.0
    assert resumo["taxa_dependencia"] == 1.0
    assert resumo["judge_model_id"] == "gemini-4-neon-low"
    assert resumo["proveniencia_tier2"] == "tier2_provisorio_intra_familia"


def test_cli_main_exportar_subcomando(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bps = [_bp_fora_escopo("bpaux_dev_cal_limiares_00000", papel="dev_cal_limiares")]
    monkeypatch.setattr(lotes_cli, "carregar_blueprints_papel", lambda *args, **kwargs: bps)

    rc = lotes_cli.main(
        [
            "exportar",
            "--papel",
            "dev_cal_limiares",
            "--lote",
            "0",
            "--tentativa",
            "1",
            "--tamanho-lote",
            "20",
            "--saida-dir",
            str(tmp_path),
        ],
    )
    assert rc == 0
    assert (tmp_path / "dev_cal_limiares_prompt_lote_0_t1.txt").is_file()
    meta = json.loads((tmp_path / "dev_cal_limiares_prompt_lote_0_t1.meta.json").read_text(encoding="utf-8"))
    assert meta["blueprint_ids"] == ["bpaux_dev_cal_limiares_00000"]


def test_carregar_blueprints_papel_roteamento(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="Papel inválido"):
        lotes_cli.carregar_blueprints_papel("papel_inexistente")

    chamadas: list[tuple[str, Any]] = []
    monkeypatch.setattr(lotes_cli, "particionar_paragrafos_manuais_por_papel", lambda: {"dev_cal_limiares": ["a"], "dev_interno": ["b"]})
    monkeypatch.setattr(
        lotes_cli,
        "gerar_blueprints_auxiliares",
        lambda **kw: chamadas.append(("aux", kw)) or [_bp_fora_escopo("bpaux_0", papel="dev_cal_limiares")],
    )
    bps_aux = lotes_cli.carregar_blueprints_papel("dev_cal_limiares", quantidade_auxiliar=12)
    assert len(bps_aux) == 1
    assert chamadas[-1][0] == "aux" and chamadas[-1][1]["quantidade"] == 12

    class _FakeDesenho:
        particoes_planejadas = {"dev_interno": {"cota": 1}}

    monkeypatch.setattr(lotes_cli, "carregar_e_validar_desenho", lambda p: _FakeDesenho())
    monkeypatch.setattr(lotes_cli, "resolver_plano_testemunha_papel", lambda papel, spec, d: {"plano": papel})
    monkeypatch.setattr(
        lotes_cli,
        "gerar_blueprints_de_plano",
        lambda **kw: chamadas.append(("oficial", kw)) or [_bp_fora_escopo("bp_0")],
    )
    bps_of = lotes_cli.carregar_blueprints_papel("dev_interno", desenho_path=tmp_path / "d.json")
    assert len(bps_of) == 1
    assert chamadas[-1][0] == "oficial" and chamadas[-1][1]["papel"] == "dev_interno"


def test_cli_main_exige_model_id_e_metadados_rt_obrigatorios(tmp_path: Path) -> None:
    meta = tmp_path / "meta.json"
    resp = tmp_path / "resp.json"
    julg = tmp_path / "julg.json"

    for args in (
        ["processar", "--papel", "dev_interno", "--tentativa", "1", "--meta", str(meta), "--respostas", str(resp), "--worker-id", "w1"],
        ["exportar-rt", "--papel", "dev_interno", "--saida", str(tmp_path / "rt.txt")],
        ["auditar-rt", "--papel", "dev_interno", "--julgamentos", str(julg), "--judge-model-id", "j", "--proveniencia-tier2", "p"],
        ["auditar-rt", "--papel", "dev_interno", "--julgamentos", str(julg), "--model-id", "m", "--proveniencia-tier2", "p"],
        ["auditar-rt", "--papel", "dev_interno", "--julgamentos", str(julg), "--model-id", "m", "--judge-model-id", "j"],
    ):
        with pytest.raises(SystemExit):
            lotes_cli.main(args)


def test_auditar_round_trip_falha_vazio_duplicados_e_paridade_inspecao(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bps = [_bp_fora_escopo("bp_dev_interno_00000")]
    cache_vazio = tmp_path / "cache_vazio.jsonl"
    julg_path = tmp_path / "julg_1.json"
    julg_path.write_text(
        json.dumps([{"id": "v7_bp_dev_interno_00000", "componentes": [{"id": "c0", "decisao": "fora_escopo", "depende_de": []}]}]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Nenhum registro válido"):
        lotes_cli.auditar_round_trip(
            papel="dev_interno",
            caminhos_julgamentos=[julg_path],
            caminho_cache=cache_vazio,
            model_id="gemini-4-hydrogen-low",
            blueprints=bps,
        )

    # Prepara cache com 1 item válido
    _, meta_path = lotes_cli.exportar_prompt_lote(
        papel="dev_interno", idx_lote=0, tentativa=1, tamanho_lote=1, saida_dir=tmp_path, blueprints=bps,
    )
    resp_path = tmp_path / "resp.json"
    resp_path.write_text(
        json.dumps([_resposta_valida("bp_dev_interno_00000", "Preciso redefinir minha senha de acesso ao portal")]),
        encoding="utf-8",
    )
    lotes_cli.processar_retorno_lote(
        papel="dev_interno",
        idx_lote=0,
        caminho_respostas=resp_path,
        caminho_meta=meta_path,
        tentativa=1,
        worker_id="w1",
        caminho_cache=cache_vazio,
        model_id="gemini-4-hydrogen-low",
        auditoria_dir=tmp_path,
        tamanho_lote=1,
        blueprints=bps,
    )

    # Duplicado entre arquivos exige flag explícita
    julg_2 = tmp_path / "julg_2.json"
    julg_2.write_text(
        json.dumps([{"id": "v7_bp_dev_interno_00000", "componentes": [{"id": "c0", "decisao": "executar", "depende_de": []}]}]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="--sobrescrever-julgamentos"):
        lotes_cli.auditar_round_trip(
            papel="dev_interno",
            caminhos_julgamentos=[julg_path, julg_2],
            caminho_cache=cache_vazio,
            model_id="gemini-4-hydrogen-low",
            blueprints=bps,
            caminho_saida=tmp_path / "out_dup_fail.json",
        )

    resumo_ovr = lotes_cli.auditar_round_trip(
        papel="dev_interno",
        caminhos_julgamentos=[julg_path, julg_2],
        caminho_cache=cache_vazio,
        model_id="gemini-4-hydrogen-low",
        sobrescrever_julgamentos=True,
        blueprints=bps,
        caminho_saida=tmp_path / "out_dup_ok.json",
    )
    assert resumo_ovr["acordos_decisao"] == 0
    assert "sobrescrevendo 1 julgamento(s) duplicado(s)" in capsys.readouterr().out

    # Paridade de _inspecionar_acordo_item com extras, duplicados e depende_de inválido
    anot_ouro = {"componentes": [{"id": "c0", "decisao": "executar", "depende_de": []}]}
    for julg_bad in (
        {"componentes": [{"id": "c0", "decisao": "executar", "depende_de": []}, {"id": "c1", "decisao": "executar", "depende_de": []}]},
        {"componentes": [{"id": "c0", "decisao": "executar", "depende_de": []}, {"id": "c0", "decisao": "executar", "depende_de": []}]},
        {"componentes": [{"id": "c0", "decisao": "executar", "depende_de": None}]},
        {"componentes": [{"id": "c0", "decisao": "executar", "depende_de": "c0"}]},
    ):
        ok_dec, ok_dep, erros = lotes_cli._inspecionar_acordo_item(anot_ouro, julg_bad)
        assert (not ok_dec or not ok_dep) and erros


def test_coletar_aberturas_cache_deduplica_por_blueprint_id(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache_dedup.jsonl"
    # 60 blueprints únicos; apenas bp_0 usa "Qual foi", mas repetido 4x no JSONL (sem dedup: 4/63 > 2%; com dedup: 1/60)
    linhas = [
        {
            "blueprint_id": "bp_0",
            "prompt_hash": "h1",
            "model_id": "m1",
            "anotacao": {"entrada": {"pergunta": "Qual foi a taxa de dengue hoje?"}},
        },
        {
            "blueprint_id": "bp_0",
            "prompt_hash": "h1",
            "model_id": "m1",
            "anotacao": {"entrada": {"pergunta": "Qual foi a incidência de zika ontem?"}},
        },
        {
            "blueprint_id": "bp_0",
            "prompt_hash": "h2",
            "model_id": "m1",
            "anotacao": {"entrada": {"pergunta": "Qual foi a mortalidade de dengue?"}},
        },
        {
            "blueprint_id": "bp_0",
            "prompt_hash": "h1",
            "model_id": "m1",
            "anotacao": {"entrada": {"pergunta": "Qual foi o total de óbitos de dengue?"}},
        },
    ] + [
        {
            "blueprint_id": f"bp_{i}",
            "prompt_hash": "h1" if i % 2 else "h2",
            "model_id": "m1",
            "anotacao": {"entrada": {"pergunta": f"Item {i} diverso para contagem"}},
        }
        for i in range(1, 60)
    ]
    cache_path.write_text("\n".join(json.dumps(x) for x in linhas) + "\n", encoding="utf-8")

    ab = lotes_cli._coletar_aberturas_cache(
        cache_path,
        prompt_hash="h1",
        prompt_hashes_aceitos=["h1", "h2"],
        model_id_cache="m1",
    )
    assert "qual foi" not in ab


def test_processar_salva_cache_antes_auditoria_e_alinha_rejeitados_duplicados(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bps = [_bp_fora_escopo("bp_dev_interno_00000"), _bp_fora_escopo("bp_dev_interno_00001")]
    _, meta_path = lotes_cli.exportar_prompt_lote(
        papel="dev_interno", idx_lote=0, tentativa=1, tamanho_lote=2, saida_dir=tmp_path, blueprints=bps,
    )
    # bp_00000 tem 1a entrada inválida e 2a válida; bp_00001 tem 2 inválidas com motivos distintos
    resp_path = tmp_path / "resp_dup.json"
    resp_path.write_text(
        json.dumps(
            [
                {"blueprint_id": "bp_dev_interno_00000", "historico": [], "pergunta_marcada": "sem marcador?", "evidencias_citadas": []},
                _resposta_valida("bp_dev_interno_00000", "Preciso resetar minha senha de acesso"),
                {"blueprint_id": "bp_dev_interno_00001", "historico": [], "pergunta_marcada": "sem marcador?", "evidencias_citadas": []},
                {"blueprint_id": "bp_dev_interno_00001", "historico": ["hist"], "pergunta_marcada": "[[c0|a]]", "evidencias_citadas": []},
            ],
        ),
        encoding="utf-8",
    )
    aud = lotes_cli.processar_retorno_lote(
        papel="dev_interno",
        idx_lote=0,
        caminho_respostas=resp_path,
        caminho_meta=meta_path,
        tentativa=1,
        worker_id="w1",
        caminho_cache=tmp_path / "cache.jsonl",
        model_id="gemini-4-hydrogen-low",
        auditoria_dir=tmp_path,
        tag="dup",
        tamanho_lote=2,
        blueprints=bps,
    )
    assert aud["aprovados_ids"] == ["bp_dev_interno_00000"]
    motivo_01_tel = next(iter(aud["telemetria_estilo"]["motivos_por_estilo"]["formal_gestor"].keys()))
    assert aud["rejeitados_detalhe"] == {"bp_dev_interno_00001": motivo_01_tel}

    # Falha ao salvar no cache não deve gravar auditoria (permite retry sem TENTATIVA_JA_AUDITADA)
    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("disk full simulado")

    monkeypatch.setattr(lotes_cli, "salvar_cache_realizacoes_jsonl", _boom)
    with pytest.raises(RuntimeError, match="disk full simulado"):
        lotes_cli.processar_retorno_lote(
            papel="dev_interno",
            idx_lote=0,
            caminho_respostas=resp_path,
            caminho_meta=meta_path,
            tentativa=1,
            worker_id="w1",
            caminho_cache=tmp_path / "cache2.jsonl",
            model_id="gemini-4-hydrogen-low",
            auditoria_dir=tmp_path,
            tag="falha_cache",
            tamanho_lote=2,
            blueprints=bps,
        )
    assert not (tmp_path / "auditoria_dev_interno_lote_0_falha_cache_t1.json").exists()

