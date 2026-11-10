import argparse
import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from torch import nn
from transformers import PreTrainedTokenizerFast

from experiments.dataset_analitico import treinar_cli
from experiments.dataset_analitico.treinar_cli import configurar_reprodutibilidade


def test_configurar_reprodutibilidade_reproduz_sorteios():
    configurar_reprodutibilidade(7)
    primeiro = (torch.rand(3).tolist(), np.random.rand(2).tolist())
    configurar_reprodutibilidade(7)
    segundo = (torch.rand(3).tolist(), np.random.rand(2).tolist())
    assert primeiro == segundo


def test_cli_expoe_opcao_de_balanceamento():
    resultado = subprocess.run([sys.executable, "-m", "experiments.dataset_analitico.treinar_cli", "--help"],
                               capture_output=True, text=True, check=True)
    assert "--balancear" in resultado.stdout
    assert "--modo" in resultado.stdout
    assert "--acumulacao" in resultado.stdout
    assert "--lr-encoder" in resultado.stdout
    assert "--lr-cabeca" in resultado.stdout
    assert "--sha256-treino" in resultado.stdout
    assert "--sha256-desenvolvimento" in resultado.stdout


@pytest.mark.parametrize("alterar", [False, True])
def test_principal_verifica_hash_no_fluxo_de_treino(tmp_path, monkeypatch, alterar):
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(8, 2)
            self.config = SimpleNamespace(hidden_size=2)

        def forward(self, input_ids, attention_mask):
            return (self.emb(input_ids),)

    base = Tokenizer(models.WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "[PAD]": 3}, unk_token="[UNK]"))
    base.pre_tokenizer = pre_tokenizers.Whitespace()
    base.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=base, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]")
    carregamentos = []

    def carregar_tokenizer(*args, **kwargs):
        carregamentos.append("tokenizer")
        return tokenizer

    def carregar_encoder(*args, **kwargs):
        carregamentos.append("encoder")
        return Encoder()

    monkeypatch.setattr(treinar_cli.AutoTokenizer, "from_pretrained", carregar_tokenizer)
    monkeypatch.setattr(treinar_cli.AutoModel, "from_pretrained", carregar_encoder)
    linha = {"id": "x", "entrada": {"pergunta": "Olá", "contexto": []},
             "alvo_json": json.dumps({"decisao": "executar"})}
    for parte in ("treino", "desenvolvimento"):
        (tmp_path / f"{parte}.jsonl").write_text(json.dumps(linha) + "\n", encoding="utf-8")
    digest = hashlib.sha256((tmp_path / "treino.jsonl").read_bytes()).hexdigest()
    if alterar:
        (tmp_path / "treino.jsonl").write_text(json.dumps({**linha, "id": "modificado"}) + "\n", encoding="utf-8")
    args = argparse.Namespace(semente=42, cpu=True, modelo="local", revisao=None, exports=tmp_path,
                              saida=tmp_path / "saida", epocas=1, limite=16, taxa=0.001,
                              balancear=False, sha256_treino=digest, sha256_desenvolvimento=digest)
    if alterar:
        with pytest.raises(ValueError, match="SHA-256 divergente"):
            treinar_cli.principal(args)
        assert not args.saida.exists()
        assert carregamentos == []
    else:
        resultado = treinar_cli.principal(args)
        assert resultado["sha256_treino"] == digest
        assert resultado["sha256_desenvolvimento"] == digest
        assert json.loads((args.saida / "metricas.json").read_text())["sha256_treino"] == digest


@pytest.mark.parametrize("parte_adulterada", ["treino", "desenvolvimento"])
def test_rejeita_dados_adulterados_antes_de_carregar_modelo(tmp_path, monkeypatch, parte_adulterada):
    linha = {"id": "x", "entrada": {"pergunta": "Olá", "contexto": []},
             "alvo_json": json.dumps({"decisao": "executar"})}
    conteudo = (json.dumps(linha) + "\n").encode()
    for parte in ("treino", "desenvolvimento"):
        (tmp_path / f"{parte}.jsonl").write_bytes(conteudo)
    digest = hashlib.sha256(conteudo).hexdigest()
    (tmp_path / f"{parte_adulterada}.jsonl").write_bytes(conteudo + b" ")
    chamadas = []

    def nao_carregar(*args, **kwargs):
        chamadas.append("chamado")
        raise AssertionError("modelo não deve ser carregado")

    monkeypatch.setattr(treinar_cli.AutoTokenizer, "from_pretrained", nao_carregar)
    monkeypatch.setattr(treinar_cli.AutoModel, "from_pretrained", nao_carregar)
    args = argparse.Namespace(semente=42, cpu=True, modelo="local", revisao=None, exports=tmp_path,
                              saida=tmp_path / "saida", epocas=1, limite=16, taxa=0.001,
                              balancear=False, sha256_treino=digest, sha256_desenvolvimento=digest)
    with pytest.raises(ValueError, match="SHA-256 divergente"):
        treinar_cli.principal(args)
    assert chamadas == []
    assert not args.saida.exists()


def test_reverifica_dados_alterados_durante_carregamento_do_modelo(tmp_path, monkeypatch):
    linha = {"id": "x", "entrada": {"pergunta": "Olá", "contexto": []},
             "alvo_json": json.dumps({"decisao": "executar"})}
    conteudo = (json.dumps(linha) + "\n").encode()
    for parte in ("treino", "desenvolvimento"):
        (tmp_path / f"{parte}.jsonl").write_bytes(conteudo)
    digest = hashlib.sha256(conteudo).hexdigest()

    def carregar_tokenizer(*args, **kwargs):
        (tmp_path / "treino.jsonl").write_bytes(conteudo + b" ")
        return object()

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=2)
            self.peso = nn.Parameter(torch.zeros(1))

    monkeypatch.setattr(treinar_cli.AutoTokenizer, "from_pretrained", carregar_tokenizer)
    monkeypatch.setattr(treinar_cli.AutoModel, "from_pretrained", lambda *a, **k: Encoder())
    args = argparse.Namespace(semente=42, cpu=True, modelo="local", revisao=None, exports=tmp_path,
                              saida=tmp_path / "saida", epocas=1, limite=16, taxa=0.001,
                              balancear=False, sha256_treino=digest, sha256_desenvolvimento=digest)
    with pytest.raises(ValueError, match="SHA-256 divergente"):
        treinar_cli.principal(args)
    assert not args.saida.exists()
