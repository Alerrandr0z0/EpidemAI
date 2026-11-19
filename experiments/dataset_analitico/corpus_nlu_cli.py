"""Validação e materialização local de treino/dev; nunca abre a reserva."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from epidemai.nlu.canon_trecho_nlu import trecho_canonico
from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, validar_anotacao
from .reserva_nlu import validar_revisoes

PAPEIS = ("treino", "desenvolvimento")
ARQUIVOS = ("treino.jsonl", "desenvolvimento.jsonl", "revisoes.json", "catalogo.json")


def validar_lote_nlu(anotacoes: list, revisoes: list[dict], catalogo: dict) -> dict:
    """Agrega validação estrutural, revisão IA e proveniência declarada.

    Identificadores e alegações de fonte não provam ausência de semelhança
    semântica ou que a revisão tenha realmente ocorrido em outro contexto.
    """
    if not isinstance(anotacoes, list) or not isinstance(revisoes, list) or not isinstance(catalogo, dict):
        raise ValueError("lote inválido")
    anotacoes = [validar_anotacao(a) for a in anotacoes]
    familias = catalogo.get("familias")
    if not isinstance(familias, list):
        raise ValueError("catálogo sem famílias")
    erros, pendentes = [], []
    por_familia = {}
    for familia in familias:
        if not isinstance(familia, dict) or not isinstance(familia.get("chave_semantica"), str):
            erros.append({"id": None, "motivo": "família inválida"})
            continue
        chave = familia["chave_semantica"]
        if not chave.strip() or chave in por_familia:
            erros.append({"id": None, "motivo": "família duplicada ou vazia"})
            continue
        if familia.get("particao") not in PAPEIS:
            erros.append({"id": None, "motivo": "catálogo contém partição não permitida"})
        por_familia[chave] = familia
    por_revisao = {r.get("id"): r for r in revisoes if isinstance(r, dict) and isinstance(r.get("id"), str)}
    ids = {a.id for a in anotacoes}
    if set(por_familia) != {a.familia_id for a in anotacoes}:
        erros.append({"id": None, "motivo": "catálogo contém famílias ausentes do lote"})
    if set(por_revisao) - ids:
        erros.append({"id": None, "motivo": "revisão sem anotação"})
    particoes = {}
    for a in anotacoes:
        familia = por_familia.get(a.familia_id)
        if familia is None or familia.get("particao") not in PAPEIS:
            erros.append({"id": a.id, "motivo": "família ausente ou partição não permitida"})
            continue
        particoes[a.id] = familia["particao"]
        revisao = por_revisao.get(a.id, {})
        if revisao and revisao.get("particao") != familia["particao"]:
            erros.append({"id": a.id, "motivo": "família cruza partições"})
        fonte = familia.get("fonte")
        fontes = revisao.get("fontes_conferidas")
        if not isinstance(fonte, str) or not fonte.strip() or not isinstance(fontes, list) or fonte not in fontes:
            pendentes.append({"id": a.id, "motivo": "fonte ausente ou não conferida"})
        if any(not trecho_canonico(a.entrada, c.trecho) for c in a.componentes):
            erros.append({"id": a.id, "motivo": "trecho_nao_canonico"})
    if len(particoes) != len(ids):
        return {"erros": erros, "pendentes": pendentes, "exploratorios": []}
    resultado = validar_revisoes(anotacoes, revisoes, modo="ia_exploratoria",
                                 finalidade="corpus", particoes=particoes)
    resultado["erros"] = erros + resultado["erros"]
    resultado["pendentes"] = pendentes + resultado["pendentes"]
    bloqueados = {item["id"] for item in resultado["erros"] + resultado["pendentes"]}
    if None in bloqueados:
        bloqueados.update(ids)
    for campo in ("aprovados", "exploratorios", "revisoes_cadeia", "elegiveis_primarios"):
        resultado[campo] = [id_ for id_ in resultado[campo] if id_ not in bloqueados]
    return resultado


def _carregar(base: Path) -> tuple[dict[str, bytes], list[AnotacaoNLU], list, dict]:
    base = Path(base)
    conteudo = {}
    for nome in ARQUIVOS:
        caminho = base / nome
        if caminho.is_symlink() or not caminho.is_file() or caminho.stat().st_nlink != 1:
            raise ValueError(f"entrada ausente ou não segura: {nome}")
        conteudo[nome] = caminho.read_bytes()
    anotacoes = []
    localizacao = {}
    for papel in PAPEIS:
        for linha in conteudo[f"{papel}.jsonl"].splitlines():
            if linha.strip():
                anotacao = AnotacaoNLU.model_validate_json(linha)
                anotacoes.append(anotacao)
                localizacao[anotacao.id] = papel
    revisoes, catalogo = json.loads(conteudo["revisoes.json"]), json.loads(conteudo["catalogo.json"])
    if isinstance(catalogo, dict) and isinstance(catalogo.get("familias"), list):
        papeis = {f.get("chave_semantica"): f.get("particao") for f in catalogo["familias"] if isinstance(f, dict)}
        if any(a.familia_id in papeis and papeis[a.familia_id] != localizacao[a.id] for a in anotacoes):
            raise ValueError("arquivo de anotação cruza partições")
    return conteudo, anotacoes, revisoes, catalogo


def materializar_nlu(base: Path, destino: Path) -> dict:
    """Copia exclusivamente arquivos de treino/dev validados; manifestos por último."""
    base, destino = Path(base), Path(destino)
    if destino.exists() and (not destino.is_dir() or any(destino.iterdir())):
        raise ValueError("destino deve estar vazio")
    if destino.resolve() == base.resolve() or destino.resolve().is_relative_to(base.resolve()):
        raise ValueError("destino deve ficar fora da base")
    conteudo, anotacoes, revisoes, catalogo = _carregar(base)
    resultado = validar_lote_nlu(anotacoes, revisoes, catalogo)
    if resultado["erros"] or resultado["pendentes"]:
        raise ValueError("lote contém erros ou pendências")
    por_id = {a.id: a for a in anotacoes}
    por_familia = {f["chave_semantica"]: f for f in catalogo["familias"]}
    manifestos = {}
    for papel in PAPEIS:
        linhas = [AnotacaoNLU.model_validate_json(linha) for linha in conteudo[f"{papel}.jsonl"].splitlines() if linha.strip()]
        if not linhas or any(por_familia[a.familia_id]["particao"] != papel or a.id not in por_id for a in linhas):
            raise ValueError("conteúdo cruza partições ou está vazio")
        nome = f"{papel}.jsonl"
        manifestos[papel] = {"versao": "1.0.0", "arquivos": [{
            "papel": papel, "caminho": nome, "sha256": hashlib.sha256(conteudo[nome]).hexdigest(),
            "ids": [a.id for a in linhas], "familias": sorted({a.familia_id for a in linhas}),
        }]}
    destino.mkdir(parents=True, exist_ok=True)
    for nome in ARQUIVOS:
        with (destino / nome).open("xb") as arquivo:
            arquivo.write(conteudo[nome])
    for papel, manifesto in manifestos.items():
        with (destino / f"manifesto_{papel}.json").open("xb") as arquivo:
            arquivo.write((json.dumps(manifesto, ensure_ascii=False, indent=2) + "\n").encode())
    return {"total": len(anotacoes), "manifestos": {p: f"manifesto_{p}.json" for p in PAPEIS}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("acao", choices=["validar"])
    parser.add_argument("base", type=Path)
    args = parser.parse_args()
    _, anotacoes, revisoes, catalogo = _carregar(args.base)
    resultado = validar_lote_nlu(anotacoes, revisoes, catalogo)
    print(json.dumps(resultado, ensure_ascii=False, indent=2))
    if resultado["erros"] or resultado["pendentes"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
