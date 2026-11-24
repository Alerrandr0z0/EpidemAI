"""Testes unitários do validador de partições, proveniência e bordas K5 (v7)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, ComponenteNLU, EntradaNLU, Trecho
from experiments.dataset_analitico.corpus.particoes import (
    ORIGEM_LEGADO_K5,
    ORIGEM_LEGADO_MIGRADO_K5,
    PAPEIS_V7,
    validar_corpus_v7,
    validar_particoes_v7,
)


def _sha(dados: bytes) -> str:
    return hashlib.sha256(dados).hexdigest()


def _anotacao(
    id_: str,
    familia_id: str,
    pergunta: str,
    *,
    componentes: list[ComponenteNLU] | None = None,
    esclarecimento: str | None = None,
) -> AnotacaoNLU:
    if componentes is None and esclarecimento is None:
        componentes = [
            ComponenteNLU(
                id="c0",
                trecho=Trecho(fonte="pergunta", inicio=0, fim=len(pergunta), texto=pergunta),
                decisao="executar",
                depende_de=[],
            )
        ]
    return AnotacaoNLU(
        versao="2.0.0",
        id=id_,
        familia_id=familia_id,
        entrada=EntradaNLU(pergunta=pergunta, historico=[]),
        componentes=componentes or [],
        esclarecimento=esclarecimento,
    )


def _prov_nativa(anotacao: AnotacaoNLU, *, raiz_id: str, template_id: str = "tpl-1") -> dict:
    return {
        "id": anotacao.id,
        "familia_id": anotacao.familia_id,
        "origem": "v7_sintese",
        "raiz_id": raiz_id,
        "template_id": template_id,
        "evidencia_revisao": {"autor": "autor_a", "revisor": "revisor_b", "revisao_cega": True, "desacordo": False},
    }


def _prov_migrado_k5(anotacao: AnotacaoNLU, *, com_revisao: bool = False) -> dict:
    reg: dict = {
        "id": anotacao.id,
        "familia_id": anotacao.familia_id,
        "origem": ORIGEM_LEGADO_MIGRADO_K5 if not com_revisao else ORIGEM_LEGADO_K5,
        "raiz_id": None,
        "template_id": None,
        "evidencia_legado": {
            "arquivo": "v6/treino.jsonl",
            "sha256": "a" * 64,
            "anotacao_k4_sha256": "b" * 64,
        },
    }
    if com_revisao:
        reg["evidencia_revisao"] = {"autor": "migrador", "revisor": "revisor_k5"}
    return reg


def _montar_em_disco(tmp_path: Path, lotes: dict[str, list[AnotacaoNLU]], proveniencias: dict[str, dict]):
    base = tmp_path / "corpus"
    base.mkdir(parents=True, exist_ok=True)
    manifestos: dict[str, tuple[Path, str]] = {}
    for papel in PAPEIS_V7:
        arq = base / f"{papel}.jsonl"
        linhas = "\n".join(a.model_dump_json() for a in lotes[papel])
        arq.write_text((linhas + "\n") if linhas else "", encoding="utf-8")
        sha_dados = _sha(arq.read_bytes())
        papel_arq = "desenvolvimento" if papel in {"dev_interno", "dev_calibracao"} else papel
        man_obj = {
            "versao": "2.0.0",
            "arquivos": [
                {
                    "papel": papel_arq,
                    "caminho": f"{papel}.jsonl",
                    "sha256": sha_dados,
                    "ids": [a.id for a in lotes[papel]],
                    "familias": sorted({a.familia_id for a in lotes[papel]}),
                }
            ],
        }
        man_path = base / f"manifesto_{papel}.json"
        man_path.write_text(json.dumps(man_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifestos[papel] = (man_path, _sha(man_path.read_bytes()))
    prov_path = base / "proveniencia.yaml"
    prov_path.write_text(yaml.safe_dump(list(proveniencias.values()), allow_unicode=True), encoding="utf-8")
    return base, manifestos, prov_path


def _corpus_base_valido() -> tuple[dict[str, list[AnotacaoNLU]], dict[str, dict]]:
    p_rev = "óbito em sp e casos no rj"
    comp_reverso = [
        ComponenteNLU(
            id="c0",
            trecho=Trecho(fonte="pergunta", inicio=0, fim=11, texto="óbito em sp"),
            decisao="executar",
            depende_de=["c1"],
        ),
        ComponenteNLU(
            id="c1",
            trecho=Trecho(fonte="pergunta", inicio=14, fim=len(p_rev), texto="casos no rj"),
            decisao="executar",
            depende_de=[],
        ),
    ]
    a_tr_mig = _anotacao("tr-mig", "fam-tr-mig", "internações srag mg")
    a_tr_rev = _anotacao("tr-rev", "fam-tr-rev", p_rev, componentes=comp_reverso)
    a_dev_i = _anotacao("dev-i-1", "fam-dev-i", "vacinação covid pa")
    a_dev_c = _anotacao("dev-c-1", "fam-dev-c", "critério definição srag")
    a_hold = _anotacao("hold-1", "fam-hold", "internações gripes rs")

    lotes = {
        "treino": [a_tr_mig, a_tr_rev],
        "dev_interno": [a_dev_i],
        "dev_calibracao": [a_dev_c],
        "holdout_externo": [a_hold],
    }
    prov = {
        a_tr_mig.id: _prov_migrado_k5(a_tr_mig, com_revisao=False),
        a_tr_rev.id: _prov_migrado_k5(a_tr_rev, com_revisao=True),
        a_dev_i.id: _prov_nativa(a_dev_i, raiz_id="rz-dev-i"),
        a_dev_c.id: _prov_nativa(a_dev_c, raiz_id="rz-dev-c"),
        a_hold.id: _prov_nativa(a_hold, raiz_id="rz-hold"),
    }
    return lotes, prov


def test_validar_particoes_aceita_migrado_k5_e_yaml_e_registra_arestas_reversas(tmp_path):
    lotes, prov = _corpus_base_valido()
    base, manifestos, prov_path = _montar_em_disco(tmp_path, lotes, prov)

    rel = validar_particoes_v7(base, manifestos=manifestos, proveniencias=prov_path)
    assert rel["distribuicoes"]["treino"]["total"] == 2
    assert rel["distribuicoes"]["treino"]["arestas_total"] == 1
    assert rel["distribuicoes"]["treino"]["arestas_reversas"] == 1
    assert rel["distribuicoes"]["treino"]["proporcao_arestas_reversas"] == pytest.approx(1.0)
    assert rel["proveniencia"]["treino"]["legado_sem_raiz"] == 2
    assert rel["proveniencia"]["dev_calibracao"]["origens"] == {"v7_sintese": 1}


def test_validar_particoes_rejeita_symlink_e_sha256_adulterado(tmp_path):
    lotes, prov = _corpus_base_valido()
    base, manifestos, prov_path = _montar_em_disco(tmp_path, lotes, prov)

    alvo_real = tmp_path / "externo.yaml"
    alvo_real.write_text(prov_path.read_text(encoding="utf-8"), encoding="utf-8")
    prov_link = base / "prov_link.yaml"
    prov_link.symlink_to(alvo_real)
    with pytest.raises(ValueError, match="symlink"):
        validar_particoes_v7(base, manifestos=manifestos, proveniencias=prov_link)

    man_dev_path, _ = manifestos["dev_interno"]
    manifestos["dev_interno"] = (man_dev_path, "0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        validar_particoes_v7(base, manifestos=manifestos, proveniencias=prov_path)


def test_rejeita_migrado_k5_fora_de_treino_ou_metadado_invalido():
    lotes, prov = _corpus_base_valido()
    alvo = lotes["dev_calibracao"][0]
    prov[alvo.id] = _prov_migrado_k5(alvo, com_revisao=False)
    with pytest.raises(ValueError, match="treino"):
        validar_corpus_v7(lotes, proveniencias=prov)

    lotes, prov = _corpus_base_valido()
    prov["tr-mig"]["raiz_id"] = "rz-indevida"
    with pytest.raises(ValueError, match="raiz_id=None"):
        validar_corpus_v7(lotes, proveniencias=prov)

    lotes, prov = _corpus_base_valido()
    prov["tr-mig"]["familia_id"] = "fam-errada"
    with pytest.raises(ValueError, match="familia_id divergente"):
        validar_corpus_v7(lotes, proveniencias=prov)

    lotes, prov = _corpus_base_valido()
    del prov["tr-rev"]["evidencia_revisao"]
    with pytest.raises(ValueError, match="evidencia_revisao"):
        validar_corpus_v7(lotes, proveniencias=prov)


def test_rejeita_trecho_ponte_e_preambulo_nao_saneados():
    lotes, prov = _corpus_base_valido()
    pergunta_ponte = "quantos óbitos por srag e com base nisso, liste internações"
    c0_txt = "quantos óbitos por srag"
    ponte_txt = "com base nisso, liste internações"
    idx_ponte = pergunta_ponte.index(ponte_txt)
    anot_ponte = _anotacao(
        "dev-i-1",
        "fam-dev-i",
        pergunta_ponte,
        componentes=[
            ComponenteNLU(
                id="c0",
                trecho=Trecho(fonte="pergunta", inicio=0, fim=len(c0_txt), texto=c0_txt),
                decisao="executar",
                depende_de=[],
            ),
            ComponenteNLU(
                id="c1",
                trecho=Trecho(fonte="pergunta", inicio=idx_ponte, fim=idx_ponte + len(ponte_txt), texto=ponte_txt),
                decisao="executar",
                depende_de=["c0"],
            ),
        ],
    )
    lotes["dev_interno"] = [anot_ponte]
    with pytest.raises(ValueError, match="não saneado"):
        validar_corpus_v7(lotes, proveniencias=prov)

    lotes, prov = _corpus_base_valido()
    pergunta_preamb = "olá, quantos óbitos em mg"
    anot_preamb = _anotacao(
        "dev-i-1",
        "fam-dev-i",
        pergunta_preamb,
        componentes=[
            ComponenteNLU(
                id="c0",
                trecho=Trecho(fonte="pergunta", inicio=0, fim=len(pergunta_preamb), texto=pergunta_preamb),
                decisao="executar",
                depende_de=[],
            )
        ],
    )
    lotes["dev_interno"] = [anot_preamb]
    with pytest.raises(ValueError, match="não saneado"):
        validar_corpus_v7(lotes, proveniencias=prov)


def test_rejeita_vazamento_entre_particoes():
    lotes, prov = _corpus_base_valido()
    prov["hold-1"]["raiz_id"] = prov["dev-c-1"]["raiz_id"]
    with pytest.raises(ValueError, match="raiz cruza"):
        validar_corpus_v7(lotes, proveniencias=prov)
