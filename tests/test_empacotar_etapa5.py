"""Testes do empacotador da Etapa 5."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.nlu_caminho_b.empacotar_etapa5 import empacotar_braco
from test_treinar_nlu_cli import anotacao


def _gravar_split(diretorio: Path, nome_jsonl: str, nome_manifesto: str, papel: str, item_id: str, familia: str) -> None:
    item = anotacao(item_id, familia)
    jsonl = diretorio / nome_jsonl
    jsonl.write_text(item.model_dump_json() + "\n", encoding="utf-8")
    manifesto = {
        "versao": "2.0.0",
        "arquivos": [
            {
                "papel": papel,
                "caminho": nome_jsonl,
                "sha256": hashlib.sha256(jsonl.read_bytes()).hexdigest(),
                "ids": [item.id],
                "familias": [item.familia_id],
            }
        ],
    }
    (diretorio / nome_manifesto).write_text(json.dumps(manifesto), encoding="utf-8")


def test_empacotar_braco_gera_zip_valido_para_controle_e_candidata(tmp_path):
    dados = tmp_path / "dados"
    dados.mkdir()
    _gravar_split(dados, "treino_controle.jsonl", "manifesto_treino_controle.json", "treino", "t_ctrl", "f_trn")
    _gravar_split(dados, "treino_caminho_b.jsonl", "manifesto_treino_cb.json", "treino", "t_cb", "f_trn")
    _gravar_split(dados, "dev_epoca.jsonl", "manifesto_dev_epoca.json", "desenvolvimento", "d_ep", "f_ep")
    _gravar_split(dados, "dev_calibracao.jsonl", "manifesto_dev_calibracao.json", "desenvolvimento", "d_cal", "f_cal")
    _gravar_split(dados, "dev_transferencia_b.jsonl", "manifesto_dev_transferencia_b.json", "desenvolvimento", "d_tr", "f_tr")

    cfg = tmp_path / "config_cb.json"
    cfg.write_text("{}", encoding="utf-8")

    for braco in ("controle", "candidata"):
        info = empacotar_braco(
            braco,
            tmp_path / f"pacote_{braco}.zip",
            dados_dir=dados,
            config_path=cfg,
        )
        assert info["braco"] == braco
        assert (tmp_path / f"pacote_{braco}.zip").is_file()
