"""Testes unitários da Etapa 1 da v8.0 (p_gap_dropout, Mahalanobis++ nativo e OOD assimétrico)."""

from __future__ import annotations

import pytest
import torch

from epidemai.nlu.decodificacao_nlu import calcular_distancia_mahalanobis
from epidemai.nlu.modelo_nlu import ModeloNLU
from experiments.dataset_analitico.ciclo_nlu import _ajustar_mahalanobis_ood
from experiments.dataset_analitico.treinar_nlu_cli import validar_config
from test_tokens_nlu import TokenizerFalso


class _EncV7(torch.nn.Module):
    def __init__(self, dimensao: int = 8) -> None:
        super().__init__()
        self.embedding = torch.nn.Embedding(4096, dimensao)
        self.proj = torch.nn.Linear(dimensao, dimensao)
        self.config = type("_Cfg", (), {"hidden_size": dimensao})()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h = self.proj(self.embedding(input_ids))
        return (h * attention_mask.unsqueeze(-1),)


def _criar_bert_micro(destino) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

    vocab = {
        "[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[MASK]": 4,
        "quantos": 5, "casos": 6, "em": 7, "srag": 8, "sp": 9,
        "defina": 10, "gripe": 11, "qual": 12, "receita": 13,
        "futuro": 14, "xyz": 15, "obitos": 16, "hoje": 17,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]",
    )
    cfg = BertConfig(
        vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32, max_position_embeddings=64,
    )
    destino.mkdir(parents=True, exist_ok=True)
    BertModel(cfg).save_pretrained(destino)
    fast_tok.save_pretrained(destino)


def _exemplo_smoke(uid: str, pergunta: str, decisao: str, familia_id: str) -> dict:
    return {
        "id": uid,
        "versao": "2.0.0",
        "familia_id": familia_id,
        "entrada": {"pergunta": pergunta, "historico": []},
        "componentes": [
            {
                "id": "c1",
                "trecho": {"fonte": "pergunta", "inicio": 0, "fim": len(pergunta), "texto": pergunta},
                "decisao": decisao,
                "depende_de": [],
            }
        ],
        "esclarecimento": None,
    }


def test_modelo_nlu_p_gap_dropout_validacao_e_comportamento() -> None:
    with pytest.raises(ValueError, match="p_gap_dropout"):
        ModeloNLU(_EncV7(8), dimensao=8, versao_contrato="2.0.0", p_gap_dropout=1.0)
    with pytest.raises(ValueError, match="p_gap_dropout"):
        ModeloNLU(_EncV7(8), dimensao=8, versao_contrato="2.0.0", p_gap_dropout=True)  # type: ignore[arg-type]

    torch.manual_seed(7)
    m_zero = ModeloNLU(_EncV7(8), dimensao=8, versao_contrato="2.0.0", p_gap_dropout=0.0)
    m_drop = ModeloNLU(_EncV7(8), dimensao=8, versao_contrato="2.0.0", p_gap_dropout=0.5)
    m_drop.load_state_dict(m_zero.state_dict())

    estados = torch.randn((10, 8), dtype=torch.float32)
    spans = [(0, 3), (5, 9)]

    m_zero.eval()
    m_drop.eval()
    with torch.no_grad():
        out_zero_eval = m_zero.prever_spans(estados, spans)["decisoes"]
        out_drop_eval = m_drop.prever_spans(estados, spans)["decisoes"]
    assert torch.allclose(out_zero_eval, out_drop_eval, atol=1e-6)

    m_drop.train()
    torch.manual_seed(123)
    saidas_treino = [m_drop.prever_spans(estados, spans)["decisoes"].detach() for _ in range(8)]
    assert any(not torch.allclose(saidas_treino[0], s, atol=1e-6) for s in saidas_treino[1:])


def test_ajustar_mahalanobis_l2_nativo() -> None:
    from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, ComponenteNLU, EntradaNLU, Trecho
    from epidemai.nlu.tokens_nlu import preparar_entrada

    tok = TokenizerFalso()
    exemplos = []
    for i, dec in enumerate(("executar", "clarificar", "fora_escopo", "nao_respondível", "documental")):
        ent = EntradaNLU(pergunta=f"termo{i} consulta", historico=[])
        tokens = preparar_entrada(ent, tok, limite=32, orcamento_tokens=64, data_referencia="2026-06-15")
        anot = AnotacaoNLU(
            versao="2.0.0",
            id=f"m_{i}",
            familia_id="f",
            entrada=ent,
            componentes=[
                ComponenteNLU(
                    id="c0",
                    trecho=Trecho(fonte="pergunta", inicio=0, fim=len(ent.pergunta), texto=ent.pergunta),
                    decisao=dec,
                    depende_de=[],
                )
            ],
            esclarecimento=None,
        )
        exemplos.append({"ouro": anot, "tokens": tokens})

    modelo = ModeloNLU(_EncV7(8), dimensao=8, versao_contrato="2.0.0")
    mah_l2 = _ajustar_mahalanobis_ood(modelo, exemplos, tamanho_lote=4, normalizar_l2=True)
    assert mah_l2 is not None
    assert mah_l2.get("normalizar_l2") is True
    normas = torch.linalg.vector_norm(mah_l2["medias"], dim=-1)
    assert torch.allclose(normas, torch.ones_like(normas), atol=1e-5)

    emb = torch.randn(8, dtype=torch.float32).numpy()
    mah_np = {k: (v.numpy() if hasattr(v, "numpy") else v) for k, v in mah_l2.items()}
    d1 = calcular_distancia_mahalanobis(emb, mah_np)
    d2 = calcular_distancia_mahalanobis(5.0 * emb, mah_np)
    assert d1 is not None and d2 is not None
    assert d1 == pytest.approx(d2, rel=1e-5)


def test_validar_config_v8_novas_chaves() -> None:
    import json
    from pathlib import Path

    cfg_base = json.loads(
        (Path(__file__).resolve().parents[1] / "experiments" / "nlu_caminho_b" / "config_cb_v8.json").read_text(
            encoding="utf-8"
        )
    )
    cfg = {
        **cfg_base,
        "p_gap_dropout": 0.30,
        "mahalanobis_normalizar_l2": True,
    }
    validar_config(cfg)
    with pytest.raises(ValueError, match="p_gap_dropout"):
        validar_config({**cfg, "p_gap_dropout": 0.9})
    with pytest.raises(ValueError, match="mahalanobis_normalizar_l2"):
        validar_config({**cfg, "mahalanobis_normalizar_l2": "sim"})


def test_pipeline_e2e_v8_micro_bert_empacotamento(tmp_path) -> None:
    import json
    from pathlib import Path
    from types import SimpleNamespace
    import zipfile

    import numpy as np
    from transformers import AutoModel, AutoTokenizer

    from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU
    from epidemai.nlu.runtime_numpy import MotorNLUNumPy
    from experiments.dataset_analitico.ciclo_nlu import ajustar_nlu
    from experiments.dataset_analitico.treino_nlu import anexar_tokens_ascii_mahalanobis, montar_exemplo
    from experiments.nlu_caminho_b.avaliar_nlu_split import avaliar_split
    from experiments.nlu_caminho_b.avaliar_ood_v5 import avaliar_ood_v5
    from experiments.nlu_caminho_b.empacotar_etapa5 import empacotar_braco
    from experiments.nlu_caminho_b.run_etapa5_colab import _caminhos_braco, _exportar_fp16, _resolver_dados_dir

    raiz = Path(__file__).resolve().parents[1]
    cfg_real = json.loads((raiz / "experiments" / "nlu_caminho_b" / "config_cb_v8.json").read_text(encoding="utf-8"))
    validar_config(cfg_real)
    assert cfg_real["p_gap_dropout"] == pytest.approx(0.15)
    assert cfg_real["dfr_epocas"] == 0
    assert cfg_real["mahalanobis_normalizar_l2"] is True
    assert "mahalanobis_subcentroides" not in cfg_real
    assert cfg_real["calibracao_seletiva"]["preservar_classes_seguras_ood"] is True

    loc_c, drv_c = _caminhos_braco(tmp_path / "loc", tmp_path / "drv", "candidata", 42, versao="v8")
    assert loc_c.name == "cb_v8_candidata_s42" and drv_c.name == "cb_v8_candidata_s42"

    torch.manual_seed(42)
    modelo_dir = tmp_path / "modelo_micro_v8"
    _criar_bert_micro(modelo_dir)

    cfg_micro = {
        **cfg_real,
        "modelo": str(modelo_dir),
        "revisao": "a" * 40,
        "revisao_tokenizer": "a" * 40,
        "epocas": 2,
        "paciencia_epocas": 2,
        "tamanho_lote": 4,
        "amp": False,
        "limite": 32,
        "orcamento_tokens": 128,
        "taxa": 1e-3,
        "taxa_cabecas": 5e-3,
        "candidatos_limiares": [
            {"bio": 0.01, "decisao": 0.01, "dependencia": 0.5, "margem_dependencia": 0.0},
        ],
        "calibracao_seletiva": {
            "risco_maximo_indevidas": 1.0,
            "candidatos_max_comp": [4],
            "preservar_classes_seguras_baixa_confianca": True,
            "preservar_classes_seguras_ood": True,
            "acao_fallback": "clarificar",
            "criterio_indevidas": "estrito",
            "quantil_mahalanobis": 0.995,
        },
    }
    cfg_micro_path = tmp_path / "config_micro_v8.json"
    cfg_micro_path.write_text(json.dumps(cfg_micro), encoding="utf-8")

    treino_raw = [
        _exemplo_smoke("tr1", "quantos casos srag sp", "executar", "fam_exec"),
        _exemplo_smoke("tr2", "quantos casos obitos hoje", "executar", "cf_dataref_rel_hoje"),
        _exemplo_smoke("tr3", "defina gripe", "documental", "fam_doc"),
        _exemplo_smoke("tr4", "qual receita xyz", "fora_escopo", "fam_fe_a"),
        _exemplo_smoke("tr5", "quantos casos futuro", "nao_respondível", "fam_nr"),
        _exemplo_smoke("tr6", "quantos casos", "clarificar", "fam_clar"),
    ]
    dev_ep_raw = [
        _exemplo_smoke("ep1", "quantos casos srag", "executar", "fam_ep_exec"),
        _exemplo_smoke("ep2", "defina srag", "documental", "fam_ep_doc"),
        _exemplo_smoke("ep3", "qual receita gripe", "fora_escopo", "fam_ep_fe"),
        _exemplo_smoke("ep4", "quantos obitos futuro", "nao_respondível", "fam_ep_nr"),
    ]
    dev_cal_raw = [
        _exemplo_smoke("ca1", "quantos casos hoje sp", "executar", "cf_dataref_cal"),
        _exemplo_smoke("ca2", "defina casos", "documental", "fam_cal_doc"),
        _exemplo_smoke("ca3", "qual receita xyz", "fora_escopo", "fam_cal_fe"),
        _exemplo_smoke("ca4", "casos futuro", "nao_respondível", "fam_cal_nr"),
    ]

    tokenizer = AutoTokenizer.from_pretrained(modelo_dir, local_files_only=True, use_fast=True)
    encoder = AutoModel.from_pretrained(modelo_dir, local_files_only=True)
    modelo = ModeloNLU(
        encoder,
        versao_contrato="2.0.0",
        dimensao=encoder.config.hidden_size,
        logit_norm_apenas_treino=False,
        p_gap_dropout=0.15,
    )

    def _prep(rows: list[dict]) -> list[dict]:
        out = []
        for row in rows:
            ex = montar_exemplo(
                AnotacaoNLU.model_validate(row),
                tokenizer,
                limite=32,
                orcamento_tokens=128,
                data_referencia="2026-06-15",
            )
            ex["familia_id"] = row["familia_id"]
            out.append(ex)
        return out

    trn_ex = _prep(treino_raw)
    cal_ex = _prep(dev_cal_raw)
    anexar_tokens_ascii_mahalanobis(trn_ex, tokenizer, limite=32, orcamento_tokens=128)
    anexar_tokens_ascii_mahalanobis(cal_ex, tokenizer, limite=32, orcamento_tokens=128)

    saida_ckpt = tmp_path / "ckpt_v8"
    resumo = ajustar_nlu(
        modelo,
        trn_ex,
        _prep(dev_ep_raw),
        config=cfg_micro,
        saida=saida_ckpt,
        hashes={"manifesto_treino": "ht", "manifesto_dev": "he", "manifesto_dev_calibracao": "hc"},
        dev_calibracao=cal_ex,
    )
    assert "melhor_epoca" in resumo

    fp16_pt = tmp_path / "melhor_fp16.pt"
    _exportar_fp16(saida_ckpt / "melhor.pt", fp16_pt)
    recarregado = torch.load(fp16_pt, map_location="cpu", weights_only=True)
    assert recarregado["politica_seletiva"]["preservar_classes_seguras_ood"] is True
    assert recarregado["mahalanobis_ood"]["normalizar_l2"] is True
    assert recarregado["mahalanobis_ood"]["medias"].shape[0] == 5
    assert "dfr" not in recarregado

    modelo.eval()
    estados = torch.randn((8, encoder.config.hidden_size), dtype=torch.float32)
    spans = [(0, 3), (4, 8)]
    with torch.no_grad():
        out_pt, _ = modelo.prever_spans_e_embeddings(estados, spans)
    heads_np = {
        k: v.detach().cpu().numpy()
        for k, v in modelo.state_dict().items()
        if not k.startswith(("encoder.", "relacao_temporal."))
    }
    motor = MotorNLUNumPy(
        infer_request=SimpleNamespace(infer=lambda x: {}),
        tokenizer=SimpleNamespace(),
        pesos_heads=heads_np,
        id_inicio=2,
        id_fim=3,
        id_pad=0,
        versao_contrato="2.0.0",
    )
    out_np, _ = motor.prever_spans_e_embeddings(estados.numpy(), spans)
    assert np.allclose(out_np["decisoes"], out_pt["decisoes"].numpy(), atol=1e-4)

    split_path = tmp_path / "split.jsonl"
    split_path.write_text("\n".join(json.dumps(x) for x in dev_ep_raw) + "\n", encoding="utf-8")
    res_split = avaliar_split(fp16_pt, modelo_dir, cfg_micro_path, split_path, tamanho_lote=2, data_referencia_padrao="2026-06-15")
    assert res_split["mahalanobis_ood"]["n"] == 4

    ood_path = tmp_path / "ood.jsonl"
    ood_rows = [
        {"id": "o1", "estrato_ood": "in_domain", "pergunta": "quantos casos srag sp"},
        {"id": "o2", "estrato_ood": "anomalia_entrada", "pergunta": "xyz xyz xyz"},
    ]
    ood_path.write_text("\n".join(json.dumps(x) for x in ood_rows) + "\n", encoding="utf-8")
    assert avaliar_ood_v5(fp16_pt, modelo_dir, cfg_micro_path, ood_path, data_referencia="2026-06-15", tamanho_lote=2)["n"] == 2

    dados_v8 = raiz / "experiments" / "nlu_caminho_b" / "dados_etapa5_v8"
    if dados_v8.is_dir():
        for braco in ("candidata", "controle"):
            dest = tmp_path / f"pacote_v8_{braco}.zip"
            info = empacotar_braco(
                braco,
                dest,
                dados_dir=dados_v8,
                config_path=raiz / "experiments" / "nlu_caminho_b" / "config_cb_v8.json",
                versao="v8",
            )
            assert info["dados_subpasta"] == "dados_etapa5_v8"
            assert info["bytes"] > 0
            extr = tmp_path / f"extr_{braco}"
            with zipfile.ZipFile(dest, "r") as zf:
                assert "experiments/nlu_caminho_b/dados_etapa5_v8/dev_transferencia_b.jsonl" in zf.namelist()
                zf.extractall(extr)
            assert _resolver_dados_dir(extr, "v8") == extr / "experiments" / "nlu_caminho_b" / "dados_etapa5_v8"
            assert _resolver_dados_dir(extr, None) == extr / "experiments" / "nlu_caminho_b" / "dados_etapa5_v8"
