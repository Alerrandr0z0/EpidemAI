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

