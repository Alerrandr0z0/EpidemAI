"""Constroi os dois pacotes do par 1 (controle/candidata) a partir do pacote D2.

Unica diferenca entre eles: config_treino.json. Ambos aplicam a emenda de
dev_aprendizagem (40 IDs reservados; 110 permanecem para escolha de epoca).
Nao altera codigo de treino, dados de treino, categorias ou limiares.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

D2 = Path.home() / ".local/state/epidemai/e41-d2c.N8w4LqRz/pacote_v7_d2_lite.zip"
AUD = Path(__file__).resolve().parents[1]
MANIFESTO = AUD / "dev_aprendizagem/manifesto.json"
CONFIG_D3 = AUD / "d3/config_v7_d3.json"
SAIDA = Path.home() / ".local/state/epidemai/e41-d3-par1"
RAIZ_ANTIGA = "pacote_v7_d2"
RAIZ_NOVA = "pacote_v7_d3"


def sha(dados: bytes) -> str:
    return hashlib.sha256(dados).hexdigest()


def main() -> None:
    reservado = set(json.loads(MANIFESTO.read_text())["ids"])
    cfg_d3 = json.loads(CONFIG_D3.read_text())
    with zipfile.ZipFile(D2) as zf:
        entradas = {n: zf.read(n) for n in zf.namelist()}
    cfg_d2 = json.loads(entradas[f"{RAIZ_ANTIGA}/config_treino.json"])
    # Emenda autorizada pelo usuario: paciencia 3 em AMBOS os bracos.
    # A comparacao controle/candidata continua com uma unica variavel.
    cfg_d2["paciencia_epocas"] = 3
    cfg_d3["paciencia_epocas"] = 3
    assert [k for k in set(cfg_d2) | set(cfg_d3) if cfg_d2.get(k) != cfg_d3.get(k)] == ["pesos_perda"]
    assert cfg_d2["paciencia_epocas"] == cfg_d3["paciencia_epocas"] == 3

    dados_dev = [json.loads(l) for l in entradas[f"{RAIZ_ANTIGA}/dados/desenvolvimento.jsonl"].decode().splitlines() if l.strip()]
    ids_dev = [r["id"] for r in dados_dev]
    assert len(ids_dev) == len(set(ids_dev)) == 150 and reservado <= set(ids_dev)
    mantidos = [r for r in dados_dev if r["id"] not in reservado]
    assert len(mantidos) == 110

    if SAIDA.exists():
        shutil.rmtree(SAIDA)
    SAIDA.mkdir(parents=True)
    resumos = {}
    for variante, cfg in (("controle", cfg_d2), ("candidata", cfg_d3)):
        arquivos = {}
        for nome, dados in entradas.items():
            novo = nome.replace(RAIZ_ANTIGA, RAIZ_NOVA, 1) if nome.startswith(RAIZ_ANTIGA) else nome
            arquivos[novo] = bytearray(dados)
        arquivos[f"{RAIZ_NOVA}/config_treino.json"] = bytearray(
            (json.dumps(cfg, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
        )
        arquivos[f"{RAIZ_NOVA}/dados/desenvolvimento.jsonl"] = bytearray(
            ("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in mantidos) + "\n").encode()
        )
        man_dev = json.loads(bytes(arquivos[f"{RAIZ_NOVA}/manifesto_desenvolvimento.json"]))
        man_dev["arquivos"][0]["ids"] = [r["id"] for r in mantidos]
        man_dev["arquivos"][0]["familias"] = sorted({r["familia_id"] for r in mantidos})
        man_dev["arquivos"][0]["sha256"] = sha(bytes(arquivos[f"{RAIZ_NOVA}/dados/desenvolvimento.jsonl"]))
        arquivos[f"{RAIZ_NOVA}/manifesto_desenvolvimento.json"] = bytearray(
            (json.dumps(man_dev, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
        )
        arquivos["eval/dev_aprendizagem.jsonl"] = bytearray(
            ("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in dados_dev if r["id"] in reservado) + "\n").encode()
        )
        inv = json.loads(bytes(arquivos[f"{RAIZ_NOVA}/inventario.json"]))
        pesos = next(
            Path.home().glob(".cache/huggingface/hub/models--Itau-Unibanco--NorBERTo-base/snapshots/*/model.safetensors")
        )
        assert sha(pesos.read_bytes()) == inv["arquivos"]["modelo/model.safetensors"], "pesos locais divergentes"
        for nome in list(inv["arquivos"]):
            if nome == "modelo/model.safetensors":
                continue  # o runner baixa do HF; apenas o hash e fixado no inventario
            alvo = f"{RAIZ_NOVA}/{nome}"
            if alvo not in arquivos:
                raise ValueError(f"arquivo de inventario ausente: {nome}")
            inv["arquivos"][nome] = sha(bytes(arquivos[alvo]))
        inv["manifesto_dev_sha256"] = inv["arquivos"]["manifesto_desenvolvimento.json"]
        arquivos[f"{RAIZ_NOVA}/inventario.json"] = bytearray(
            (json.dumps(inv, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
        )

        destino = SAIDA / f"pacote_v7_d3_{variante}.zip"
        with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as zf:
            for nome, dados in arquivos.items():
                zf.writestr(nome, bytes(dados))
        with zipfile.ZipFile(destino) as zf:
            inv_final = json.loads(zf.read(f"{RAIZ_NOVA}/inventario.json"))
            for nome, esperado in inv_final["arquivos"].items():
                if nome == "modelo/model.safetensors":
                    continue  # fornecido pelo HF em tempo de execucao
                assert sha(zf.read(f"{RAIZ_NOVA}/{nome}")) == esperado, nome
            cfg_final = json.loads(zf.read(f"{RAIZ_NOVA}/config_treino.json"))
            dev_final = [json.loads(l) for l in zf.read(f"{RAIZ_NOVA}/dados/desenvolvimento.jsonl").decode().splitlines() if l.strip()]
            aprender = [json.loads(l) for l in zf.read("eval/dev_aprendizagem.jsonl").decode().splitlines() if l.strip()]
            assert len(dev_final) == 110 and len(aprender) == 40
            assert not ({r["id"] for r in dev_final} & reservado)
            assert {r["id"] for r in aprender} == reservado
            assert cfg_final == cfg
            resumos[variante] = {
                "zip": str(destino),
                "zip_sha256": sha(destino.read_bytes()),
                "inventario_sha256": sha(zf.read(f"{RAIZ_NOVA}/inventario.json")),
                "config_sha256": sha(zf.read(f"{RAIZ_NOVA}/config_treino.json")),
                "dev_restante": len(dev_final),
                "dev_aprendizagem": len(aprender),
            }
    # A unica diferenca de configuracao entre os dois pacotes e a variavel declarada.
    assert [k for k in set(cfg_d2) | set(cfg_d3) if cfg_d2.get(k) != cfg_d3.get(k)] == ["pesos_perda"]
    (SAIDA / "resumo.json").write_text(json.dumps(resumos, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(resumos, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
