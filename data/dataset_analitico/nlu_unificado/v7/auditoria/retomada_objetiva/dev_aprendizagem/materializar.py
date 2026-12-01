"""Emenda prospectiva autorizada — materializar o papel experimental isolado.

Não altera o manifesto canônico nem adiciona papel a `PAPEIS_V7`.
A seleção é determinística e anterior a qualquer medição de aprendizagem.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[3]
SAIDA = Path(__file__).resolve().parent / "manifesto.json"
SEMENTE = "20261201"
TAMANHO = 40
HASH_DESENHO_ORIGINAL = "ba651524ec8a5312bb6887a309b2e68ff0a4aae2998dc762c97e14c7710bfcec"


def carregar(nome: str) -> tuple[list[dict], str]:
    bruto = (BASE / nome).read_bytes()
    return [json.loads(l) for l in bruto.decode().splitlines() if l.strip()], hashlib.sha256(bruto).hexdigest()


def main() -> None:
    dev_bruto, hash_dev = carregar("cache_dev_interno.jsonl")
    treino, hash_treino = carregar("cache_treino.jsonl")
    # O cache contém 161 linhas mas apenas 150 IDs de anotação distintos;
    # D2 selecionou época sobre 150 previsões. Dedup por ID, mantendo a
    # primeira ocorrência em ordem de arquivo.
    por_id: dict[str, dict] = {}
    for r in dev_bruto:
        por_id.setdefault(r["anotacao"]["id"], r)
    dev = list(por_id.values())
    ordem = sorted(
        por_id,
        key=lambda i: (hashlib.sha256(f"{SEMENTE}|{i}".encode()).hexdigest(), i),
    )
    escolhidos = ordem[:TAMANHO]
    selecionados = [por_id[i] for i in escolhidos]

    decisoes = Counter(
        d for r in selecionados for d in {c["decisao"] for c in r["anotacao"]["componentes"]}
    )
    familias = {r["anotacao"]["familia_id"] for r in selecionados}
    familias_treino = {r["anotacao"]["familia_id"] for r in treino}
    manifesto = {
        "versao": "1.0",
        "status": "experimental_isolado_nao_canonico",
        "papel": "dev_aprendizagem",
        "semente": SEMENTE,
        "tamanho": TAMANHO,
        "regra": "ordenacao por sha256(semente|blueprint_id) sobre dev_interno; primeiros 40",
        "fonte_dev": "cache_dev_interno.jsonl",
        "hash_dev_sha256": hash_dev,
        "hash_treino_sha256": hash_treino,
        "hash_desenho_original_sha256": HASH_DESENHO_ORIGINAL,
        "regra_epoca": "dev_interno_menos_dev_aprendizagem",
        "ids": escolhidos,
        "chave_identidade": "anotacao.id (150 unicos no cache; 161 linhas com 11 IDs repetidos)",
        "cobertura": {
            "decisoes": dict(sorted(decisoes.items())),
            "familias": len(familias),
            "pedidos_multiplas_decisoes": sum(
                1 for r in selecionados if len({c["decisao"] for c in r["anotacao"]["componentes"]}) > 1
            ),
            "intersecao_familias_treino": len(familias & familias_treino),
        },
        "restricoes": [
            "nao promover a papel canonico",
            "nao usar para selecao de epoca ou calibracao de limiares",
            "nao atribuir a holdout ou reserva",
            "auditar disjuncao por familia e componente antes de qualquer treino",
        ],
    }
    canonico = json.dumps(manifesto, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    manifesto["manifesto_sha256"] = hashlib.sha256(canonico).hexdigest()
    SAIDA.write_text(json.dumps(manifesto, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("manifesto:", manifesto["manifesto_sha256"], "| ids:", len(escolhidos), "| cobertura:", manifesto["cobertura"])


if __name__ == "__main__":
    main()
