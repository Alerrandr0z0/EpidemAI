"""Testes de regressão para calibração automática e carga heads-only em ``ServicoNLU``."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from epidemai.nlu.decodificacao_nlu import LimiaresNLU, PoliticaSeletivaNLU
from epidemai.nlu.modelo_nlu import ModeloNLU
from epidemai.nlu.servico import ServicoNLU


class _DummyEncoder(torch.nn.Module):
    def __init__(self, hidden: int = 8) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden)
        self.proj = torch.nn.Linear(hidden, hidden)

    def forward(self, input_ids, attention_mask):
        return (torch.zeros((input_ids.shape[0], input_ids.shape[1], 8)),)


class _DummyTok:
    is_fast = True


def _criar_checkpoint_dummy(
    tmp_path: Path,
    *,
    limiares: dict | None = None,
    politica_seletiva: dict | None = None,
) -> tuple[Path, str, dict]:
    revisao = "a" * 40
    cfg = {
        "limite": 64,
        "orcamento_tokens": 128,
        "versao_contrato": "2.0.0",
        "classes_decisao": ["executar", "clarificar", "fora_escopo", "nao_respondível", "documental"],
        "revisao": revisao,
        "cabecas_v5": True,
        "cabecas_v6": True,
        "usar_crf": True,
    }
    modelo = ModeloNLU(
        _DummyEncoder(8),
        dimensao=8,
        versao_contrato="2.0.0",
    )
    payload: dict = {"modelo": modelo.state_dict(), "config": cfg}
    if limiares is not None:
        payload["limiares"] = limiares
    if politica_seletiva is not None:
        payload["politica_seletiva"] = politica_seletiva

    ckpt = tmp_path / "melhor_fp16.pt"
    torch.save(payload, ckpt)
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    return ckpt, sha, cfg


def _patch_transformers_dummy(monkeypatch) -> None:
    import transformers

    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        classmethod(lambda cls, *a, **kw: SimpleNamespace(hidden_size=8)),
    )
    monkeypatch.setattr(
        transformers.AutoModel,
        "from_config",
        classmethod(lambda cls, *a, **kw: _DummyEncoder(8)),
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        classmethod(lambda cls, *a, **kw: _DummyTok()),
    )


def test_servico_nlu_herda_limiares_e_politica_do_checkpoint(tmp_path: Path, monkeypatch) -> None:
    _patch_transformers_dummy(monkeypatch)
    ckpt, sha, cfg = _criar_checkpoint_dummy(
        tmp_path,
        limiares={"bio": 0.45, "decisao": 0.6, "dependencia": 0.45, "margem_dependencia": 0.05},
        politica_seletiva={"limiar_confianca": 0.0, "max_componentes_aceitos": 4, "acao_fallback": "clarificar"},
    )
    srv = ServicoNLU(
        checkpoint=ckpt,
        base="dummy",
        revisao=cfg["revisao"],
        config=cfg,
        sha256_checkpoint=sha,
    )
    assert srv._limiares.bio == pytest.approx(0.45)
    assert srv._limiares.decisao == pytest.approx(0.6)
    assert srv._politica.limiar_confianca == pytest.approx(0.0)

    # Override explícito prevalece sobre o checkpoint
    srv_override = ServicoNLU(
        checkpoint=ckpt,
        base="dummy",
        revisao=cfg["revisao"],
        config=cfg,
        sha256_checkpoint=sha,
        limiares=LimiaresNLU(bio=0.55, decisao=0.5, dependencia=0.5, margem_dependencia=0.1),
        politica=PoliticaSeletivaNLU(limiar_confianca=0.8, max_componentes_aceitos=3, acao_fallback="abster"),
    )
    assert srv_override._limiares.bio == pytest.approx(0.55)
    assert srv_override._politica.limiar_confianca == pytest.approx(0.8)


def test_servico_nlu_fallback_defaults_quando_ausentes_no_checkpoint(tmp_path: Path, monkeypatch) -> None:
    _patch_transformers_dummy(monkeypatch)
    ckpt, sha, cfg = _criar_checkpoint_dummy(tmp_path)
    srv = ServicoNLU(
        checkpoint=ckpt,
        base="dummy",
        revisao=cfg["revisao"],
        config=cfg,
        sha256_checkpoint=sha,
    )
    assert srv._limiares.bio == pytest.approx(0.5)
    assert srv._limiares.decisao == pytest.approx(0.5)
    assert srv._politica.limiar_confianca == pytest.approx(0.75)


def test_servico_nlu_numpy_openvino_nao_instancia_automodel(tmp_path: Path, monkeypatch) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    import transformers
    from epidemai.nlu import servico as servico_mod

    _patch_transformers_dummy(monkeypatch)
    monkeypatch.setattr(
        transformers.AutoModel,
        "from_config",
        classmethod(lambda cls, *a, **kw: (_ for _ in ()).throw(AssertionError("não deveria chamar AutoModel.from_config"))),
    )

    ckpt, sha, cfg = _criar_checkpoint_dummy(
        tmp_path,
        limiares={"bio": 0.45, "decisao": 0.6, "dependencia": 0.45, "margem_dependencia": 0.05},
        politica_seletiva={"limiar_confianca": 0.0, "max_componentes_aceitos": 4, "acao_fallback": "clarificar"},
    )
    ov_dir = tmp_path / "ov"
    ov_dir.mkdir()
    ov_xml = ov_dir / "norberto_encoder_int8.xml"
    ov_xml.write_text("<net/>", encoding="utf-8")

    tok = Tokenizer(models.WordLevel(vocab={"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "[PAD]": 3}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(str(ov_dir / "tokenizer.json"))

    raw = torch.load(ckpt, map_location="cpu", weights_only=True)
    heads = {k: v.contiguous() for k, v in raw["modelo"].items() if not k.startswith("encoder.")}
    heads_path = ov_dir / "norberto_heads.safetensors"
    save_file(heads, str(heads_path))
    heads_sha = hashlib.sha256(heads_path.read_bytes()).hexdigest()
    (ov_dir / "norberto_meta.json").write_text(
        json.dumps(
            {
                "checkpoint_sha256": sha,
                "heads_sha256": heads_sha,
                "hidden_size": 8,
                "token_especiais": {"inicio": 1, "fim": 2, "pad": 3},
                "config": cfg,
                "limiares": raw["limiares"],
                "politica_seletiva": raw["politica_seletiva"],
            }
        ),
        encoding="utf-8",
    )

    class _FakeCore:
        def compile_model(self, *args, **kwargs):
            return SimpleNamespace(create_infer_request=lambda: SimpleNamespace(infer=lambda x: {}))

    monkeypatch.setattr(servico_mod, "obter_core_openvino", lambda: _FakeCore())

    srv = ServicoNLU(
        checkpoint=ckpt,
        base="dummy",
        revisao=cfg["revisao"],
        config=cfg,
        sha256_checkpoint=sha,
        openvino_xml=ov_xml,
    )
    assert srv._openvino_ativo is True
    assert srv._limiares.decisao == pytest.approx(0.6)

    with pytest.raises(ValueError, match="SHA256"):
        ServicoNLU(
            checkpoint=ckpt,
            base="dummy",
            revisao=cfg["revisao"],
            config=cfg,
            sha256_checkpoint="0" * 64,
            openvino_xml=ov_xml,
        )


def test_servico_nlu_rejeita_temperatura_invalida_e_repassa_data_referencia(tmp_path: Path, monkeypatch) -> None:
    _patch_transformers_dummy(monkeypatch)
    ckpt, sha, cfg = _criar_checkpoint_dummy(tmp_path)
    cfg_bad = {**cfg, "temperatura_decisao": 0.0}
    with pytest.raises(ValueError, match="temperatura_decisao"):
        ServicoNLU(
            checkpoint=ckpt,
            base="dummy",
            revisao=cfg["revisao"],
            config=cfg_bad,
            sha256_checkpoint=sha,
        )

    from datetime import date
    from epidemai.nlu import servico as servico_mod

    srv = ServicoNLU(
        checkpoint=ckpt,
        base="dummy",
        revisao=cfg["revisao"],
        config={**cfg, "usar_data_referencia": True, "temperatura_decisao": 1.5},
        sha256_checkpoint=sha,
    )
    capturado: dict = {}

    def fake_prep(entrada, tok, *, limite, orcamento_tokens, data_referencia=None):
        capturado["data_referencia"] = data_referencia
        return {"excesso": True}

    def fake_inf(modelo, entrada, tokens, limiares, **kw):
        capturado["temperatura_decisao"] = kw.get("temperatura_decisao")
        from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU

        return AnotacaoNLU(
            versao="2.0.0", id="p", familia_id="f", entrada=entrada, componentes=[], esclarecimento="x"
        ), None, []

    monkeypatch.setattr(servico_mod, "preparar_entrada", fake_prep)
    monkeypatch.setattr(servico_mod, "inferir_preparado", fake_inf)
    srv.predizer("Qual total?", [])
    assert capturado["data_referencia"] == date.today().isoformat()
    assert capturado["temperatura_decisao"] == pytest.approx(1.5)
    srv.predizer("Qual total?", [], data_referencia="2025-09-20")
    assert capturado["data_referencia"] == "2025-09-20"


def test_servico_nlu_injeta_data_referencia_por_padrao_e_herda_config_artefato(tmp_path: Path, monkeypatch) -> None:
    from datetime import date
    from epidemai.nlu import servico as servico_mod
    from epidemai.nlu.fabrica import CONFIG_V8

    _patch_transformers_dummy(monkeypatch)
    ckpt, sha, cfg = _criar_checkpoint_dummy(
        tmp_path,
        politica_seletiva={"limiar_confianca": 0.4, "max_componentes_aceitos": 4, "acao_fallback": "clarificar"},
    )
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    raw["config"]["temperatura_decisao"] = 1.75
    raw["energia_p95_cal"] = -2.2
    torch.save(raw, ckpt)
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()

    srv = ServicoNLU(
        checkpoint=ckpt,
        base="dummy",
        revisao=cfg["revisao"],
        config={**CONFIG_V8, "revisao": cfg["revisao"], "versao_contrato": "2.0.0", "classes_decisao": cfg["classes_decisao"]},
        sha256_checkpoint=sha,
    )
    assert srv._config["temperatura_decisao"] == pytest.approx(1.75)
    assert srv._politica.limiar_energia == pytest.approx(-2.2)

    capturado: dict = {}

    def fake_prep(entrada, tok, *, limite, orcamento_tokens, data_referencia=None):
        capturado["data_referencia"] = data_referencia
        return {"excesso": True}

    def fake_inf(modelo, entrada, tokens, limiares, **kw):
        capturado["temperatura_decisao"] = kw.get("temperatura_decisao")
        from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU

        return AnotacaoNLU(
            versao="2.0.0", id="p", familia_id="f", entrada=entrada, componentes=[], esclarecimento="x"
        ), None, []

    monkeypatch.setattr(servico_mod, "preparar_entrada", fake_prep)
    monkeypatch.setattr(servico_mod, "inferir_preparado", fake_inf)
    srv.predizer("Qual total?", [])
    assert capturado["data_referencia"] == date.today().isoformat()
    assert capturado["temperatura_decisao"] == pytest.approx(1.75)
