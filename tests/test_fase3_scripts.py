"""Testes da Fase 3: benchmark_ood_v5, empacotamento v8, avaliadores e smoke test CPU."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import torch
from transformers import AutoModel, AutoTokenizer, BertConfig, BertModel, BertTokenizerFast

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, ComponenteNLU, EntradaNLU, Trecho
from experiments.dataset_analitico.avaliar_nlu_cli import criar_preditor_checkpoint
from experiments.dataset_analitico.treinar_nlu_cli import principal as treinar_principal
from experiments.nlu_caminho_b.avaliar_bench180_nlu import avaliar_benchmark_nlu
from experiments.nlu_caminho_b.avaliar_nlu_split import avaliar_split
from experiments.nlu_caminho_b.empacotar_etapa5 import (
    ARQUIVOS_CEGOS_PROIBIDOS,
    empacotar_braco,
    resolver_config_versao,
)
from experiments.nlu_caminho_b.run_etapa5_colab import (
    _caminhos_braco,
    _exportar_fp16,
    _resolver_dados_dir,
)

RAIZ = Path(__file__).resolve().parents[1]
DIR_CB = RAIZ / "experiments" / "nlu_caminho_b"


def _ler_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _criar_modelo_bert_micro(destino: Path) -> Path:
    destino.mkdir(parents=True, exist_ok=True)
    vocab = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
        "Casos", "de", "dengue", "em", "2024", "2025", "2026", "2028",
        "2", "0", "4", "5", "6", "8", "-", "/", "1", "3", "7", "9",
        "e", "óbitos", "Receita", "bolo", "guia", "vigilância", "SRAG",
        "DATA_REF", "[", "]", ":", "?", ".", ",",
    ]
    (destino / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    tok = BertTokenizerFast(vocab_file=str(destino / "vocab.txt"), do_lower_case=False)
    tok.save_pretrained(destino)
    if not (destino / "special_tokens_map.json").is_file():
        (destino / "special_tokens_map.json").write_text("{}", encoding="utf-8")
    cfg = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=128,
    )
    torch.manual_seed(42)
    BertModel(cfg).save_pretrained(destino)
    return destino


def _criar_micro_corpus(base: Path) -> dict[str, Path]:
    base.mkdir(parents=True, exist_ok=True)

    def _item(iid: str, fam: str, pergunta: str, comps: list[tuple[str, int, int, str, list[str]]]) -> AnotacaoNLU:
        return AnotacaoNLU(
            versao="2.0.0",
            id=iid,
            familia_id=fam,
            entrada=EntradaNLU(pergunta=pergunta, historico=[]),
            componentes=[
                ComponenteNLU(
                    id=cid,
                    trecho=Trecho(fonte="pergunta", inicio=ini, fim=fim, texto=pergunta[ini:fim]),
                    decisao=dec,
                    depende_de=deps,
                )
                for cid, ini, fim, dec, deps in comps
            ],
            esclarecimento=None,
        )

    splits = {
        "treino_caminho_b.jsonl": (
            "treino",
            "manifesto_treino_cb.json",
            [
                _item("tr_1", "f_tr_1", "Casos de dengue em 2024 e óbitos", [
                    ("c0", 0, 23, "executar", []),
                    ("c1", 26, 32, "executar", ["c0"]),
                ]),
                _item("tr_2", "f_tr_2", "Casos de dengue em 2028", [
                    ("c0", 0, 23, "nao_respondível", []),
                ]),
                _item("tr_3", "f_tr_3", "Receita de bolo", [
                    ("c0", 0, 15, "fora_escopo", []),
                ]),
                _item("tr_4", "f_tr_4", "guia de vigilância SRAG", [
                    ("c0", 0, 23, "documental", []),
                ]),
            ],
        ),
        "dev_epoca.jsonl": (
            "desenvolvimento",
            "manifesto_dev_epoca.json",
            [
                _item("dv_1", "f_dv_1", "Receita de bolo", [
                    ("c0", 0, 15, "fora_escopo", []),
                ]),
                _item("dv_2", "f_dv_2", "Casos de dengue em 2025", [
                    ("c0", 0, 23, "executar", []),
                ]),
            ],
        ),
        "dev_calibracao.jsonl": (
            "desenvolvimento",
            "manifesto_dev_calibracao.json",
            [
                _item("ca_1", "f_ca_1", "Receita de bolo", [
                    ("c0", 0, 15, "fora_escopo", []),
                ]),
                _item("ca_2", "f_ca_2", "Casos de dengue em 2028", [
                    ("c0", 0, 23, "nao_respondível", []),
                ]),
            ],
        ),
        "dev_transferencia_b.jsonl": (
            "desenvolvimento",
            "manifesto_dev_transferencia_b.json",
            [
                _item("tb_1", "dev_b_exec_inedito", "Casos de dengue em 2024", [
                    ("c0", 0, 23, "executar", []),
                ]),
                _item("tb_2", "f_tb_2", "Receita de bolo", [
                    ("c0", 0, 15, "fora_escopo", []),
                ]),
            ],
        ),
    }

    datas_ref = {
        "tr_1": "2026-06-15",
        "tr_2": "2026-06-15",
        "tr_3": "2026-06-15",
        "tr_4": "2026-06-15",
        "dv_1": "2026-06-15",
        "dv_2": "2026-06-15",
        "ca_1": "2026-06-15",
        "ca_2": "2026-06-15",
        "tb_1": "2026-06-15",
        "tb_2": "2026-06-15",
    }
    (base / "datas_referencia_por_id.json").write_text(json.dumps(datas_ref, indent=2), encoding="utf-8")

    manifestos: dict[str, Path] = {}
    for nome_jsonl, (papel, nome_man, itens) in splits.items():
        p_jsonl = base / nome_jsonl
        p_jsonl.write_text("\n".join(x.model_dump_json() for x in itens) + "\n", encoding="utf-8")
        man = {
            "versao": "2.0.0",
            "arquivos": [
                {
                    "papel": papel,
                    "caminho": nome_jsonl,
                    "sha256": _sha256_bytes(p_jsonl.read_bytes()),
                    "ids": [x.id for x in itens],
                    "familias": sorted({x.familia_id for x in itens}),
                }
            ],
        }
        p_man = base / nome_man
        p_man.write_text(json.dumps(man, indent=2), encoding="utf-8")
        manifestos[nome_man] = p_man
    return manifestos


def test_benchmark_ood_v5_estruturado_e_balanceado() -> None:
    caminho = DIR_CB / "benchmark_ood_v5.jsonl"
    assert caminho.is_file()
    itens = [json.loads(ln) for ln in caminho.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(itens) >= 120
    assert len({x["id"] for x in itens}) == len(itens)
    assert len({x["pergunta"] for x in itens}) == len(itens)

    estratos = Counter(x["estrato_ood"] for x in itens)
    assert set(estratos) == {"anomalia_entrada", "fora_escopo_id", "in_domain"}
    assert min(estratos.values()) >= 40
    assert max(estratos.values()) == min(estratos.values())

    subtipos_anom = {x["subtipo"] for x in itens if x["estrato_ood"] == "anomalia_entrada"}
    assert {"gibberish", "sql_injection", "string_aleatoria", "texto_corrompido"} <= subtipos_anom
    subtipos_fe = {x["subtipo"] for x in itens if x["estrato_ood"] == "fora_escopo_id"}
    assert {"poesia", "matematica", "receitas", "direito", "programacao"} <= subtipos_fe
    assert all(x["espera_rejeicao_ood"] is True for x in itens if x["estrato_ood"] == "anomalia_entrada")
    assert all(x["espera_rejeicao_ood"] is False for x in itens if x["estrato_ood"] != "anomalia_entrada")


def test_empacotar_v8_e_caminhos_runner(tmp_path: Path) -> None:
    dados = tmp_path / "dados_v8_micro"
    _criar_micro_corpus(dados)
    cfg_p = resolver_config_versao("v8")
    zip_p = tmp_path / "pacote_v8.zip"
    info = empacotar_braco(
        "candidata",
        zip_p,
        dados_dir=dados,
        config_path=cfg_p,
        versao="v8",
    )
    assert info["versao"] == "v8"
    with zipfile.ZipFile(zip_p) as zf:
        nomes = set(zf.namelist())
        assert "config_cb.json" in nomes
        assert any(n.startswith("src/epidemai/") for n in nomes)
        assert any(n.startswith("experiments/nlu_caminho_b/dados_etapa5_v8/") for n in nomes)
        for proibido in ARQUIVOS_CEGOS_PROIBIDOS:
            assert not any(n.endswith(proibido) for n in nomes)
        cfg_zip = json.loads(zf.read("config_cb.json").decode("utf-8"))
        assert cfg_zip == _ler_json(cfg_p)

    c_loc, c_drv = _caminhos_braco(tmp_path / "l", tmp_path / "d", "candidata", 42, versao="v8")
    assert c_loc.name == "cb_v8_candidata_s42"
    assert c_drv.name == "cb_v8_candidata_s42"

    trab = tmp_path / "trab"
    (trab / "experiments" / "nlu_caminho_b" / "dados_etapa5_v8").mkdir(parents=True)
    assert _resolver_dados_dir(trab, "v8").name == "dados_etapa5_v8"
    assert _resolver_dados_dir(trab, None).name == "dados_etapa5_v8"


def test_smoke_cpu_v8_e_avaliadores(tmp_path: Path) -> None:
    modelo_dir = _criar_modelo_bert_micro(tmp_path / "modelo_micro")
    dados_dir = tmp_path / "dados_micro"
    manifestos = _criar_micro_corpus(dados_dir)

    cfg = _ler_json(resolver_config_versao("v8"))
    cfg.update(
        {
            "modelo": str(modelo_dir),
            "revisao": "a" * 40,
            "revisao_tokenizer": "a" * 40,
            "epocas": 2,
            "paciencia_epocas": 2,
            "tamanho_lote": 2,
            "acumulacao": 1,
            "amp": False,
            "limite": 64,
            "orcamento_tokens": 128,
            "candidatos_limiares": [
                {"bio": 0.01, "decisao": 0.01, "dependencia": 0.5, "margem_dependencia": 0.0}
            ],
            "taxa": 1e-3,
            "taxa_cabecas": 5e-3,
            "calibracao_seletiva": {
                "risco_maximo_indevidas": 1.0,
                "acao_fallback": "clarificar",
                "criterio_indevidas": "estrito",
            },
        }
    )

    cfg_path = tmp_path / "cfg_v8.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    saida_dir = tmp_path / "saida_v8"

    def _carregador_local(c: dict):
        tok = AutoTokenizer.from_pretrained(c["modelo"], local_files_only=True, use_fast=True)
        enc = AutoModel.from_pretrained(c["modelo"], local_files_only=True, trust_remote_code=False)
        return tok, enc

    args = SimpleNamespace(
        base=dados_dir,
        manifesto_treino=manifestos["manifesto_treino_cb.json"],
        manifesto_dev=manifestos["manifesto_dev_epoca.json"],
        manifesto_dev_calibracao=manifestos["manifesto_dev_calibracao.json"],
        sha256_manifesto_treino=_sha256_bytes(manifestos["manifesto_treino_cb.json"].read_bytes()),
        sha256_manifesto_dev=_sha256_bytes(manifestos["manifesto_dev_epoca.json"].read_bytes()),
        sha256_manifesto_dev_calibracao=_sha256_bytes(manifestos["manifesto_dev_calibracao.json"].read_bytes()),
        config=cfg_path,
        saida=saida_dir,
        autorizacao_treino="SIM",
        preflight=False,
        autoriza_gpu=False,
        retomar=False,
        timeout_segundos=None,
        heartbeat_segundos=0.0,
    )
    rel = treinar_principal(args, carregador=_carregador_local)
    assert rel["melhor_epoca"] in (1, 2)
    assert (saida_dir / "melhor.pt").is_file()

    fp16_path = saida_dir / "melhor_fp16.pt"
    sha_fp16 = _exportar_fp16(saida_dir / "melhor.pt", fp16_path)
    assert len(sha_fp16) == 64

    ckpt_fp16 = torch.load(fp16_path, map_location="cpu", weights_only=False)

    # 1) avaliar_split
    res_split = avaliar_split(
        fp16_path,
        modelo_dir,
        cfg_path,
        dados_dir / "dev_transferencia_b.jsonl",
        tamanho_lote=2,
    )
    assert res_split["n"] == 2
    assert "seletivo_v5" in res_split and "mahalanobis_ood" in res_split

    # 2) avaliar_bench180_nlu
    bench_micro = tmp_path / "bench_v8.jsonl"
    bench_micro.write_text(
        "\n".join(
            json.dumps(x, ensure_ascii=False)
            for x in [
                {"id": "b1", "estrato": "E2_executavel", "decisao_nlu_caminho_b": "executar", "pergunta": "Casos de dengue em 2024"},
                {"id": "b2", "estrato": "E4_fora_catalogo", "decisao_nlu_caminho_b": "nao_respondível", "pergunta": "Casos de dengue em 2028"},
                {"id": "b3", "estrato": "E6_fora_escopo", "decisao_nlu_caminho_b": "fora_escopo", "pergunta": "Receita de bolo"},
            ]
        ) + "\n",
        encoding="utf-8",
    )
    res_bench = avaliar_benchmark_nlu(
        fp16_path,
        modelo_dir,
        cfg_path,
        bench_micro,
        data_referencia="2026-06-15",
        tamanho_lote=2,
    )
    assert res_bench["n"] == 3
    assert "seletivo_v5" in res_bench and "mahalanobis_ood" in res_bench

    # 3) avaliar_nlu_cli.criar_preditor_checkpoint (suporte v7 + logit_norm_tau + digitos)
    snapshots = {
        "config": cfg_path.read_bytes(),
        "checkpoint": fp16_path.read_bytes(),
        "modelo_config": (modelo_dir / "config.json").read_bytes(),
        "tokenizer": (modelo_dir / "tokenizer.json").read_bytes(),
        "tokenizer_config": (modelo_dir / "tokenizer_config.json").read_bytes(),
        "special_tokens_map": (modelo_dir / "special_tokens_map.json").read_bytes(),
    }
    preditor = criar_preditor_checkpoint(snapshots)
    anot_pred, conf_pred = preditor.com_confianca(
        EntradaNLU(pergunta="Casos de dengue em 2024", historico=[]),
        ckpt_fp16["limiares"],
    )
    assert anot_pred.versao == "2.0.0"
    assert 0.0 <= conf_pred <= 1.0
