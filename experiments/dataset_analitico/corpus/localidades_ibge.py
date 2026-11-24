"""Coletor offline único do catálogo oficial IBGE (27 UFs, municípios e bairros N102)."""

from __future__ import annotations

import hashlib
import json
import os
import unicodedata
import urllib.request
from pathlib import Path
from typing import Any

URL_IBGE_MUNICIPIOS = "https://servicodados.ibge.gov.br/api/v1/localidades/municipios"
URL_IBGE_BAIRROS_N102 = "https://servicodados.ibge.gov.br/api/v3/agregados/9923/localidades/N102"
CAMINHO_SNAPSHOT_PADRAO = (
    Path(__file__).resolve().parents[3]
    / "data/dataset_analitico/nlu_unificado/v7/catalogo_localidades_ibge.json"
)


def _nfc(texto: str) -> str:
    return unicodedata.normalize("NFC", str(texto)).strip()


def _buscar_json(url: str, *, timeout: int = 45) -> list[dict[str, Any]]:
    req = urllib.request.Request(url, headers={"User-Agent": "EpidemAI-DatasetBuilder/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        dados = json.loads(resp.read().decode("utf-8"))
    if not isinstance(dados, list):
        raise ValueError(f"resposta IBGE inesperada em {url}: esperado list")
    return dados


def _extrair_uf_municipio(item: dict[str, Any]) -> dict[str, Any]:
    micro = item.get("microrregiao")
    if isinstance(micro, dict) and isinstance(micro.get("mesorregiao"), dict):
        return micro["mesorregiao"]["UF"]
    reg_imed = item.get("regiao-imediata") or {}
    return reg_imed["regiao-intermediaria"]["UF"]


def calcular_sha256_conteudo_ibge(
    ufs: dict[str, dict[str, str]],
    municipios_por_uf: dict[str, list[list[str]]],
    bairros_por_uf: dict[str, list[list[str]]],
) -> str:
    """Calcula SHA-256 determinístico sobre o núcleo canônico do snapshot IBGE."""
    canon = json.dumps(
        {
            "ufs": ufs,
            "municipios_por_uf": municipios_por_uf,
            "bairros_por_uf": bairros_por_uf,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()


def construir_snapshot_ibge(
    municipios_raw: list[dict[str, Any]],
    bairros_raw: list[dict[str, Any]],
) -> dict[str, Any]:
    """Valida e organiza payloads oficiais do IBGE no snapshot canônico auditável."""
    ufs: dict[str, dict[str, str]] = {}
    municipios_por_uf_set: dict[str, set[tuple[str, str]]] = {}
    uf_por_cod_mun: dict[str, str] = {}

    for item in municipios_raw:
        cod_mun = _nfc(str(item["id"]))
        nome_mun = _nfc(item["nome"])
        uf_obj = _extrair_uf_municipio(item)
        sigla_uf = _nfc(uf_obj["sigla"])
        ufs[sigla_uf] = {
            "nome": _nfc(uf_obj["nome"]),
            "macrorregiao": _nfc(uf_obj["regiao"]["nome"]),
        }
        municipios_por_uf_set.setdefault(sigla_uf, set()).add((cod_mun, nome_mun))
        uf_por_cod_mun[cod_mun] = sigla_uf

    bairros_por_uf_set: dict[str, set[tuple[str, str]]] = {u: set() for u in ufs}
    for item in bairros_raw:
        cod_bairro = _nfc(str(item["id"]))
        cod_mun = cod_bairro[:7]
        sigla_uf = uf_por_cod_mun.get(cod_mun)
        if sigla_uf is None:
            raise ValueError(f"bairro {cod_bairro} ({item.get('nome')}) sem município {cod_mun}")
        bairros_por_uf_set[sigla_uf].add((cod_mun, _nfc(item["nome"])))

    ufs_ord = {u: ufs[u] for u in sorted(ufs)}
    muns_ord = {
        u: [[cod, nome] for cod, nome in sorted(municipios_por_uf_set.get(u, set()))]
        for u in ufs_ord
    }
    bairros_ord = {
        u: [[cod, nome] for cod, nome in sorted(bairros_por_uf_set.get(u, set()))]
        for u in ufs_ord
    }

    total_muns = sum(len(v) for v in muns_ord.values())
    total_bairros = sum(len(v) for v in bairros_ord.values())
    if len(ufs_ord) != 27:
        raise ValueError(f"esperadas 27 UFs do IBGE, obtido {len(ufs_ord)}")
    if total_muns < 5570:
        raise ValueError(f"esperados >= 5570 municípios do IBGE, obtido {total_muns}")
    if total_bairros < 17000:
        raise ValueError(f"esperados >= 17000 bairros N102 do IBGE, obtido {total_bairros}")

    sha256_conteudo = calcular_sha256_conteudo_ibge(ufs_ord, muns_ord, bairros_ord)
    return {
        "origem": "IBGE API Oficial (Localidades v1 municipios + Agregados v3 9923 N102 Censo 2022)",
        "versao": "1.0.0",
        "sha256_conteudo": sha256_conteudo,
        "total_ufs": len(ufs_ord),
        "total_municipios": total_muns,
        "total_bairros": total_bairros,
        "ufs": ufs_ord,
        "municipios_por_uf": muns_ord,
        "bairros_por_uf": bairros_ord,
    }


def salvar_snapshot_ibge(snapshot: dict[str, Any], destino: Path = CAMINHO_SNAPSHOT_PADRAO) -> None:
    """Grava o snapshot IBGE atomicamente em disco usando JSON compacto com sort_keys."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_name(f"{destino.name}.tmp")
    tmp.write_text(
        json.dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, destino)


def main() -> None:
    """Coleta payloads oficiais do IBGE e grava o snapshot versionado local."""
    municipios_raw = _buscar_json(URL_IBGE_MUNICIPIOS)
    bairros_raw = _buscar_json(URL_IBGE_BAIRROS_N102)
    snapshot = construir_snapshot_ibge(municipios_raw, bairros_raw)
    salvar_snapshot_ibge(snapshot)
    print(
        f"Snapshot IBGE salvo em {CAMINHO_SNAPSHOT_PADRAO}: "
        f"ufs={snapshot['total_ufs']} muns={snapshot['total_municipios']} "
        f"bairros={snapshot['total_bairros']} sha256={snapshot['sha256_conteudo'][:16]}"
    )


if __name__ == "__main__":
    main()
