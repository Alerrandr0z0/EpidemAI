"""Saneamento determinístico de convenções de bordas de spans para o NLU v6."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from epidemai.nlu.canon_trecho_nlu import (
    _REGEX_PONTE_COMA_V6 as _REGEX_PONTE_COMA_V6,
    _VERBOS_COMANDO_V6 as _VERBOS_COMANDO_V6,
    _construir_trecho_valido as _construir_trecho_valido,
    _sanear_regra_ponte as _sanear_regra_ponte,
    _sanear_regra_verbo as _sanear_regra_verbo,
)
from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, Trecho, validar_anotacao
from .corpus_nlu_cli import validar_lote_nlu


def sanear_anotacao_v6(anotacao: AnotacaoNLU) -> AnotacaoNLU:
    """Aplica a convenção canônica única v6 às bordas de componentes na pergunta."""
    anotacao = validar_anotacao(anotacao)
    na_pergunta = sorted(
        (comp for comp in anotacao.componentes if comp.trecho.fonte == "pergunta"),
        key=lambda comp: (comp.trecho.inicio, comp.trecho.fim),
    )
    atualizados: dict[str, Trecho] = {}
    prev_fim = 0
    for comp in na_pergunta:
        novo_trecho = _sanear_regra_verbo(anotacao.entrada, comp.trecho, prev_fim)
        if novo_trecho == comp.trecho:
            novo_trecho = _sanear_regra_ponte(anotacao.entrada, comp.trecho)
        atualizados[comp.id] = novo_trecho
        prev_fim = novo_trecho.fim

    novos_componentes = [
        comp.model_copy(update={"trecho": atualizados[comp.id]}) if comp.id in atualizados else comp
        for comp in anotacao.componentes
    ]
    return validar_anotacao(anotacao.model_copy(update={"componentes": novos_componentes}))


def _sha(dados: bytes) -> str:
    return hashlib.sha256(dados).hexdigest()


def _sanear_jsonl(origem: Path, destino: Path) -> tuple[list[AnotacaoNLU], int, dict[str, str], str]:
    anotacoes: list[AnotacaoNLU] = []
    hashes_por_id: dict[str, str] = {}
    linhas_out: list[str] = []
    alterados = 0
    for linha in origem.read_text(encoding="utf-8").splitlines():
        if not linha.strip():
            continue
        original = AnotacaoNLU.model_validate_json(linha)
        saneada = sanear_anotacao_v6(original)
        if saneada != original:
            alterados += 1
        serial = saneada.model_dump_json()
        hashes_por_id[saneada.id] = _sha(serial.encode("utf-8"))
        anotacoes.append(saneada)
        linhas_out.append(serial)
    conteudo = ("\n".join(linhas_out) + "\n").encode("utf-8") if linhas_out else b""
    destino.write_bytes(conteudo)
    return anotacoes, alterados, hashes_por_id, _sha(conteudo)


def _atualizar_revisoes(origem: Path, destino: Path, hashes_por_id: dict[str, str]) -> int:
    revisoes = json.loads(origem.read_text(encoding="utf-8"))
    atualizadas = 0
    for rev in revisoes:
        if isinstance(rev, dict) and rev.get("id") in hashes_por_id:
            novo_sha = hashes_por_id[rev["id"]]
            if rev.get("anotacao_sha256") != novo_sha:
                rev["anotacao_sha256"] = novo_sha
                atualizadas += 1
    destino.write_text(json.dumps(revisoes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return atualizadas


def _escrever_manifesto(destino: Path, *, papel: str, caminho: str, sha256: str, anotacoes: list[AnotacaoNLU]) -> None:
    manifesto = {
        "versao": "1.0.0",
        "arquivos": [
            {
                "papel": papel,
                "caminho": caminho,
                "sha256": sha256,
                "ids": [a.id for a in anotacoes],
                "familias": sorted({a.familia_id for a in anotacoes}),
            }
        ],
    }
    destino.write_text(json.dumps(manifesto, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sanear_corpus_v5_para_v6(origem: Path, destino: Path) -> dict:
    """Materializa uma cópia saneada de ``v5`` em ``destino`` sem alterar ``origem``."""
    origem, destino = Path(origem), Path(destino)
    if destino.resolve() == origem.resolve():
        raise ValueError("destino não pode sobrescrever a origem")
    if destino.exists() and (not destino.is_dir() or any(destino.iterdir())):
        raise ValueError("destino deve estar vazio")
    destino.mkdir(parents=True, exist_ok=True)

    resumo_splits: dict[str, dict] = {}
    hashes_todos: dict[str, str] = {}
    listas: dict[str, list[AnotacaoNLU]] = {}
    for nome_arq in ("treino.jsonl", "desenvolvimento.jsonl", "dev_extra.jsonl"):
        arq_in = origem / nome_arq
        if not arq_in.is_file():
            continue
        anotacoes, alt, por_id, sha_arq = _sanear_jsonl(arq_in, destino / nome_arq)
        listas[nome_arq] = anotacoes
        hashes_todos.update(por_id)
        resumo_splits[nome_arq] = {"total": len(anotacoes), "alterados": alt, "sha256": sha_arq}

    catalogo = json.loads((origem / "catalogo.json").read_text(encoding="utf-8"))
    (destino / "catalogo.json").write_text(json.dumps(catalogo, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rev_upd = _atualizar_revisoes(origem / "revisoes.json", destino / "revisoes.json", hashes_todos)
    if (origem / "revisoes_dev_extra.json").is_file():
        _atualizar_revisoes(origem / "revisoes_dev_extra.json", destino / "revisoes_dev_extra.json", hashes_todos)

    revisoes = json.loads((destino / "revisoes.json").read_text(encoding="utf-8"))
    validacao = validar_lote_nlu(listas["treino.jsonl"] + listas["desenvolvimento.jsonl"], revisoes, catalogo)
    if validacao["erros"] or validacao["pendentes"]:
        raise ValueError(f"lote v6 inválido após saneamento: {validacao['erros'][:3]} / {validacao['pendentes'][:3]}")

    mapa_manifestos = (
        ("treino", "treino.jsonl", "manifesto_treino.json"),
        ("desenvolvimento", "desenvolvimento.jsonl", "manifesto_desenvolvimento.json"),
        ("desenvolvimento", "dev_extra.jsonl", "manifesto_dev_extra.json"),
    )
    for papel, nome_arq, nome_man in mapa_manifestos:
        if nome_arq in listas:
            _escrever_manifesto(
                destino / nome_man,
                papel=papel,
                caminho=nome_arq,
                sha256=resumo_splits[nome_arq]["sha256"],
                anotacoes=listas[nome_arq],
            )
    return {"origem": str(origem), "destino": str(destino), "splits": resumo_splits, "revisoes_atualizadas": rev_upd}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origem", type=Path)
    parser.add_argument("destino", type=Path)
    args = parser.parse_args()
    print(json.dumps(sanear_corpus_v5_para_v6(args.origem, args.destino), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
