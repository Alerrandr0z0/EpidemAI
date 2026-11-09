"""Empacotamento offline reproduzível; não carrega modelos nem inicia treinamento."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .bio import exportar_joint
from .componentes import NoComponente, exportar_componentes, recompor
from .contratos import Evidencia, Exemplo, Familia, Fonte
from .exportacao import AlvoSemantico, Politica, construir_alvo, exportar_generativo, json_canonico
from .particoes import particionar
from .validacao import validar_corpus

PARTES = ("treino", "desenvolvimento", "teste")
FORMATOS = ("joint", "componentes", "generativo")
MESTRES = ("candidatos.jsonl", "familias.jsonl", "evidencias.jsonl", "fontes.json")
RELEASES = tuple(f"release/{p}.jsonl" for p in (*PARTES, "quarentena"))
SAIDAS = frozenset([f"{f}/{p}.jsonl" for f in FORMATOS for p in PARTES]
                   + ["politica.json", "cobertura.json", "manifesto.json"])


def _hash(conteudo: bytes) -> str:
    return hashlib.sha256(conteudo).hexdigest()


def _bytes_json(valor) -> bytes:
    return (json_canonico(valor) + "\n").encode("utf-8")


def _ler_jsonl(conteudo: bytes, modelo):
    return [modelo.model_validate_json(linha) for linha in conteudo.splitlines() if linha.strip()]


def _carregar(base: Path):
    # Uma única leitura identifica exatamente os bytes usados para validar/projetar.
    fontes_bytes = {nome: (base / nome).read_bytes() for nome in (*MESTRES, *RELEASES)}
    exemplos = _ler_jsonl(fontes_bytes["candidatos.jsonl"], Exemplo)
    familias = _ler_jsonl(fontes_bytes["familias.jsonl"], Familia)
    evidencias = _ler_jsonl(fontes_bytes["evidencias.jsonl"], Evidencia)
    fontes = [Fonte.model_validate(f) for f in json.loads(fontes_bytes["fontes.json"])]
    validar_corpus(exemplos, familias, evidencias, fontes)
    partes = particionar(exemplos, familias, evidencias)
    for nome, esperado in partes.items():
        atual = _ler_jsonl(fontes_bytes[f"release/{nome}.jsonl"], Exemplo)
        if sorted(atual, key=lambda e: e.id) != esperado:
            raise ValueError(f"release diverge do mestre: {nome}")
    return {p: partes[p] for p in PARTES}, fontes_bytes


def carregar_release(base: Path) -> dict[str, list[Exemplo]]:
    return _carregar(base)[0]


def preparar_pacote(
    base: Path, politica: Politica, *, politica_bytes: bytes | None = None,
) -> dict[str, bytes]:
    politica = Politica.model_validate(politica.model_dump())
    canonica = _bytes_json(politica.model_dump(mode="json"))
    if politica_bytes is None:
        politica_bytes = canonica
    if Politica.model_validate_json(politica_bytes) != politica:
        raise ValueError("bytes de política não correspondem à política fornecida")
    partes, fontes_bytes = _carregar(base)
    arquivos, cobertura, contagens = {}, {}, {f: {} for f in FORMATOS}
    por_id = {}
    for parte, exemplos in partes.items():
        projecoes = {f: [] for f in FORMATOS}
        for ex in exemplos:
            alvo = construir_alvo(ex)
            gen = exportar_generativo(ex, politica)
            comp = exportar_componentes(ex, politica)
            joint = exportar_joint(ex, politica)
            if AlvoSemantico.model_validate_json(gen["alvo_json"]) != alvo or recompor([
                NoComponente.model_validate(n) for n in comp["nos"]
            ]) != alvo:
                raise ValueError(f"perda de alvo: {ex.id}")
            if not gen["entrada"] == comp["entrada"] == joint["entrada"]:
                raise ValueError(f"entrada divergente: {ex.id}")
            projecoes["generativo"].append(gen)
            projecoes["componentes"].append(comp)
            projecoes["joint"].append(joint)
            por_id[ex.id] = {"particao": parte, "joint": joint["cobertura"],
                             "componentes": {"reconstroi_alvo": True},
                             "generativo": {"reconstroi_alvo": True}}
        cobertura[parte] = {}
        for formato, rows in projecoes.items():
            arquivos[f"{formato}/{parte}.jsonl"] = b"".join(_bytes_json(r) for r in rows)
            contagens[formato][parte] = len(rows)
            agregado = {"exemplos": len(rows), "roundtrips_exatos": len(rows) if formato != "joint" else 0,
                        "reconstroi_alvo": formato != "joint"}
            if formato == "joint":
                covs = [r["cobertura"] for r in rows]
                agregado.update(
                    exemplos_com_supervisao_local=sum(c["tokens_supervisionados"] > 0 for c in covs),
                    tokens_supervisionados=sum(c["tokens_supervisionados"] for c in covs),
                    tokens_total=sum(c["tokens_total"] for c in covs),
                    problemas=dict(Counter(p["codigo"] for c in covs for p in c["problemas"])),
                )
            cobertura[parte][formato] = agregado
    arquivos["politica.json"] = canonica
    arquivos["cobertura.json"] = _bytes_json({
        "por_particao": cobertura, "por_id": por_id,
        "aviso": "Cobertura estrutural não é desempenho neural; BIO parcial não reconstrói o alvo.",
    })
    manifesto = {
        "export_versao": "1.0.0", "contrato_versao": "0.2.0", "politica_id": politica.id,
        "politica_origem_sha256": _hash(politica_bytes), "politica_canonica_sha256": _hash(canonica),
        "origens": {nome: _hash(raw) for nome, raw in fontes_bytes.items()},
        "contagens": contagens,
        "arquivos": {nome: {"sha256": _hash(raw), "bytes": len(raw)} for nome, raw in arquivos.items()},
    }
    arquivos["manifesto.json"] = _bytes_json(manifesto)
    return arquivos


def gravar_pacote(arquivos: dict[str, bytes], destino: Path) -> None:
    if set(arquivos) != SAIDAS or any(not isinstance(raw, bytes) for raw in arquivos.values()):
        raise ValueError("lista de arquivos inválida")
    manifesto = json.loads(arquivos["manifesto.json"])
    if set(manifesto["arquivos"]) != SAIDAS - {"manifesto.json"}:
        raise ValueError("manifesto incompleto")
    for nome, registro in manifesto["arquivos"].items():
        if registro != {"sha256": _hash(arquivos[nome]), "bytes": len(arquivos[nome])}:
            raise ValueError("hash/tamanho de saída inválido")
    destino.mkdir(parents=True, exist_ok=False)
    for nome in sorted(SAIDAS - {"manifesto.json"}):
        path = destino / nome
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(arquivos[nome])
    (destino / "manifesto.json").write_bytes(arquivos["manifesto.json"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--politica", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    args = parser.parse_args()
    try:
        raw = args.politica.read_bytes()
        arquivos = preparar_pacote(args.base, Politica.model_validate_json(raw), politica_bytes=raw)
        gravar_pacote(arquivos, args.saida)
        print(json_canonico({"contagens": json.loads(arquivos["manifesto.json"])["contagens"],
                             "aviso": "BIO parcial com máscara, não parser completo; nenhum treinamento iniciado."}))
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Erro: {exc}\n")


if __name__ == "__main__":
    main()
