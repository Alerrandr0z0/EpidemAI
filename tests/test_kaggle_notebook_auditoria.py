import argparse
import ast
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch


NOTEBOOK = Path("experiments/dataset_analitico/kaggle_auditoria.ipynb")


def fontes():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


def namespace_do_notebook():
    arvore = ast.parse(fontes()[1])
    chamada = next(n for n in ast.walk(arvore) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Attribute) and n.func.attr == "Namespace")
    return compile(ast.Expression(chamada), "<namespace>", "eval")


def test_notebook_repassa_hashes_externos_para_cli():
    import os

    with patch.dict(os.environ, {"SHA_TREINO_APROVADO": "a" * 64, "SHA_DEV_APROVADO": "b" * 64}):
        args = eval(namespace_do_notebook(), {"argparse": argparse, "Path": Path, "os": os,
                                              "DIR_DADOS": Path("dados"), "DIR_MODELO": Path("modelo")})
    assert args.sha256_treino == "a" * 64
    assert args.sha256_desenvolvimento == "b" * 64


def test_notebook_recusa_hash_externo_ausente():
    import os

    with patch.dict(os.environ, {}, clear=True), pytest.raises(KeyError):
        eval(namespace_do_notebook(), {"argparse": argparse, "Path": Path, "os": os,
                                       "DIR_DADOS": Path("dados"), "DIR_MODELO": Path("modelo")})


def test_notebook_importa_json_antes_do_resumo():
    codigo = fontes()
    assert any(isinstance(n, ast.Import) and any(a.name == "json" for a in n.names)
               for fonte in codigo for n in ast.walk(ast.parse(fonte)))


def test_verificacao_de_modelo_recusa_arquivo_modificado(tmp_path):
    arvore = ast.parse(fontes()[0])
    funcoes = [n for n in arvore.body if isinstance(n, ast.FunctionDef) and n.name == "verificar_modelo"]
    assert len(funcoes) == 1, "notebook deve verificar o modelo antes de usá-lo"
    espaco = {"hashlib": hashlib}
    exec(compile(ast.Module(body=funcoes, type_ignores=[]), "<notebook>", "exec"), espaco)
    nomes = ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
    esperados = {}
    for nome in nomes:
        conteudo = nome.encode()
        (tmp_path / nome).write_bytes(conteudo)
        esperados[nome] = hashlib.sha256(conteudo).hexdigest()
    espaco["verificar_modelo"](tmp_path, esperados)
    (tmp_path / "tokenizer.json").write_bytes(b"alterado")
    with pytest.raises(ValueError, match="SHA-256"):
        espaco["verificar_modelo"](tmp_path, esperados)
    (tmp_path / "tokenizer.json").write_bytes(b"tokenizer.json")
    (tmp_path / "extra.json").write_bytes(b"extra")
    with pytest.raises(ValueError, match="arquivos de modelo"):
        espaco["verificar_modelo"](tmp_path, esperados)


def test_verificacao_modelo_recusa_link_simbolico(tmp_path):
    arvore = ast.parse(fontes()[0])
    funcao = next(n for n in arvore.body if isinstance(n, ast.FunctionDef) and n.name == "verificar_modelo")
    espaco = {"hashlib": hashlib}
    exec(compile(ast.Module(body=[funcao], type_ignores=[]), "<notebook>", "exec"), espaco)
    modelo = tmp_path / "modelo"
    modelo.mkdir()
    nomes = ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
    esperados = {}
    for nome in nomes:
        conteudo = nome.encode()
        (modelo / nome).write_bytes(conteudo)
        esperados[nome] = hashlib.sha256(conteudo).hexdigest()
    alvo = tmp_path / "copia-tokenizer"
    alvo.write_bytes(b"tokenizer.json")
    (modelo / "tokenizer.json").unlink()
    (modelo / "tokenizer.json").symlink_to(alvo)
    with pytest.raises(ValueError, match="arquivo inválido: tokenizer.json"):
        espaco["verificar_modelo"](modelo, esperados)


@pytest.mark.parametrize("cenario", [
    "valido", "ausente", "adulterado", "extra", "precarregado", "pai_precarregado",
    "init_nao_autenticado", "init_hash_ausente",
    pytest.param("pai_externo", marks=pytest.mark.xfail(
        strict=True, reason="pacote-pai namespace pode ser substituído por pacote regular em outro caminho",
    )),
])
def test_celula_preparacao_verifica_modelo_sem_treinar(tmp_path, monkeypatch, cenario):
    dados = tmp_path / "dados-expandidos"
    modulos = dados / "codigo/experiments/dataset_analitico"
    modulos.mkdir(parents=True)
    (dados / "treino.jsonl").write_text("", encoding="utf-8")
    env = {}
    for nome, variavel in (("__init__.py", "SHA_INIT_APROVADO"),
                           ("treinar_cli.py", "SHA_CLI_APROVADO"),
                           ("treino_debertinha.py", "SHA_LOADER_APROVADO")):
        conteudo = nome.encode()
        (modulos / nome).write_bytes(conteudo)
        env[variavel] = hashlib.sha256(conteudo).hexdigest()
    if cenario == "init_nao_autenticado":
        (modulos / "__init__.py").write_text("raise RuntimeError('init executado')\n", encoding="utf-8")
    modelo = tmp_path / "modelo"
    modelo.mkdir()
    arquivos = {"model.safetensors": "SHA_MODELO_APROVADO", "config.json": "SHA_CONFIG_MODELO_APROVADO",
                "tokenizer.json": "SHA_TOKENIZER_APROVADO", "tokenizer_config.json": "SHA_CONFIG_TOKENIZER_APROVADO",
                "special_tokens_map.json": "SHA_TOKENS_ESPECIAIS_APROVADO"}
    for nome, variavel in arquivos.items():
        conteudo = nome.encode()
        (modelo / nome).write_bytes(conteudo)
        env[variavel] = hashlib.sha256(conteudo).hexdigest()
    env["DIR_MODELO_APROVADO"] = str(modelo)
    if cenario == "ausente":
        (modelo / "config.json").unlink()
    elif cenario == "adulterado":
        (modelo / "tokenizer.json").write_bytes(b"alterado")
    elif cenario == "extra":
        (modelo / "extra.json").write_bytes(b"extra")
    for chave, valor in env.items():
        monkeypatch.setenv(chave, valor)
    if cenario == "init_hash_ausente":
        monkeypatch.delenv("SHA_INIT_APROVADO", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: "simulada")
    monkeypatch.setattr(sys, "path", list(sys.path))
    if cenario == "pai_externo":
        externo = tmp_path / "externo" / "experiments"
        externo.mkdir(parents=True)
        (externo / "__init__.py").write_text("# pacote externo\n", encoding="utf-8")
        sys.path.insert(0, str(externo.parent))
    for nome in list(sys.modules):
        if nome == "experiments" or nome.startswith("experiments."):
            monkeypatch.delitem(sys.modules, nome)
    fonte = fontes()[0].replace("Path('/kaggle/input')", f"Path({str(tmp_path)!r})")
    if cenario == "pai_externo":
        exec(compile(fonte, "<preparacao>", "exec"), {})
        spec = importlib.util.find_spec("experiments")
        assert spec is not None and spec.origin is None, "pacote-pai externo foi selecionado"
    elif cenario == "init_nao_autenticado":
        with pytest.raises(ValueError, match="__init__"):
            exec(compile(fonte, "<preparacao>", "exec"), {})
    elif cenario == "init_hash_ausente":
        with pytest.raises(KeyError, match="SHA_INIT_APROVADO"):
            exec(compile(fonte, "<preparacao>", "exec"), {})
    elif cenario in {"precarregado", "pai_precarregado"}:
        nome = "experiments" if cenario == "pai_precarregado" else "experiments.dataset_analitico.treinar_cli"
        anterior = types.ModuleType(nome)
        monkeypatch.setitem(sys.modules, anterior.__name__, anterior)
        with pytest.raises(RuntimeError, match="módulo.*pré-carregado"):
            exec(compile(fonte, "<preparacao>", "exec"), {})
    elif cenario == "valido":
        exec(compile(fonte, "<preparacao>", "exec"), {})
    else:
        with pytest.raises(ValueError, match="arquivos de modelo|SHA-256 divergente"):
            exec(compile(fonte, "<preparacao>", "exec"), {})


def test_celula_preparacao_avisa_se_dados_expandidos_ausente(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: "simulada")
    fonte = fontes()[0].replace("Path('/kaggle/input')", f"Path({str(tmp_path)!r})")
    with pytest.raises(FileNotFoundError, match="dados-expandidos"):
        exec(compile(fonte, "<preparacao>", "exec"), {})

