"""Checagens necessárias, mas não suficientes, para os dados da etapa 5."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

_RE_CONECTOR_DUPLICADO = re.compile(r"(?:,\s*|\s+)e\s+(?:tamb[eé]m\s+|depois\s+)?e\b", flags=re.IGNORECASE)
_RE_SPAN_INICIA_CONECTOR = re.compile(r"^(?:e\s+tamb[eé]m|e\s+depois|e|ou|mas)\s+", flags=re.IGNORECASE)
_RE_PONT_CONECTOR_MIN = re.compile(r"[.?!;]\s+e\b")
_PONT_BORDA = ".,;:?!"


def _normalizar(texto: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", texto).casefold().split())


def verificar_qualidade_estrutural(
    treino: list[dict],
    dev: list[dict],
    *,
    min_arestas_dev: int = 25,
) -> list[str]:
    """Verifica invariantes estruturais de conectores, bordas BIO e densidade de arestas."""
    erros: set[str] = set()
    for item in treino + dev:
        pergunta = item.get("entrada", {}).get("pergunta", "")
        if _RE_CONECTOR_DUPLICADO.search(pergunta):
            erros.add("conector_duplicado")
        if _RE_PONT_CONECTOR_MIN.search(pergunta):
            erros.add("pontuacao_seguida_de_conector_minusculo")
        comps = item.get("componentes", [])
        n_comps = len(comps)
        for idx, comp in enumerate(comps):
            trecho = comp.get("trecho")
            if not isinstance(trecho, dict):
                continue
            texto = trecho.get("texto", "")
            inicio = trecho.get("inicio")
            fim = trecho.get("fim")
            if isinstance(inicio, int) and isinstance(fim, int) and texto:
                if pergunta[inicio:fim] != texto:
                    erros.add("trecho_nao_alinhado_pergunta")
            if n_comps > 1 and texto:
                if _RE_SPAN_INICIA_CONECTOR.match(texto):
                    erros.add("span_inicia_com_conector")
                if texto[0] in _PONT_BORDA or (idx < n_comps - 1 and texto[-1] in _PONT_BORDA):
                    erros.add("span_borda_pontuacao_interna")

    total_arestas_dev = sum(
        len(comp.get("depende_de", []))
        for item in dev
        for comp in item.get("componentes", [])
    )
    if total_arestas_dev < min_arestas_dev:
        erros.add("dev_arestas_insuficientes")
    return sorted(erros)


def verificar_dados(
    treino: list[dict],
    dev: list[dict],
    *,
    estrito: bool = False,
    min_arestas_dev: int = 25,
    tamanho_dev_esperado: int = 150,
) -> list[str]:
    erros = []
    if len(dev) != tamanho_dev_esperado:
        erros.append("dev_tamanho_incorreto")
    todos = treino + dev
    ids = [item["id"] for item in todos]
    if len(ids) != len(set(ids)):
        erros.append("ids_duplicados")
    textos_treino = [_normalizar(item["entrada"]["pergunta"]) for item in treino]
    textos_dev = [_normalizar(item["entrada"]["pergunta"]) for item in dev]
    novos = [
        texto for item, texto in zip(treino, textos_treino, strict=True)
        if item["id"].startswith("cb_trn_")
    ]
    if len(novos) != len(set(novos)):
        erros.append("adicoes_texto_duplicado")
    if set(textos_treino) & set(textos_dev):
        erros.append("treino_dev_texto_compartilhado")
    quantitativos = [
        item
        for item in dev
        if item.get("familia_id") == "dev_b_exec_inedito"
        and len(item.get("componentes", [])) == 1
        and item["componentes"][0].get("decisao") == "executar"
        and item.get("entrada", {}).get("pergunta", "").strip()
    ]
    if len(quantitativos) < 40:
        erros.append("dev_quantitativo_insuficiente")
    if estrito:
        for codigo in verificar_qualidade_estrutural(treino, dev, min_arestas_dev=min_arestas_dev):
            if codigo not in erros:
                erros.append(codigo)
    return erros


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--treino", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--estrito", action="store_true")
    parser.add_argument("--min-arestas-dev", type=int, default=25)
    parser.add_argument("--tamanho-dev", type=int, default=150)
    args = parser.parse_args()
    treino = [json.loads(linha) for linha in args.treino.read_text().splitlines() if linha.strip()]
    dev = [json.loads(linha) for linha in args.dev.read_text().splitlines() if linha.strip()]
    erros = verificar_dados(
        treino,
        dev,
        estrito=args.estrito,
        min_arestas_dev=args.min_arestas_dev,
        tamanho_dev_esperado=args.tamanho_dev,
    )
    print(json.dumps({"erros": erros, "aprovacao_integral": False}, ensure_ascii=False))
    return int(bool(erros))


if __name__ == "__main__":
    raise SystemExit(main())
