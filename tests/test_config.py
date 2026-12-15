import pytest
from epidemai.core.config import Settings


def test_top_k_pool_default_e_vinte_e_customizavel():
    assert Settings().top_k_pool == 20
    assert Settings(top_k_pool=15).top_k_pool == 15
    with pytest.raises(ValueError, match="top_k_pool não pode ser negativo"):
        Settings(top_k_pool=-1)


def test_rerank_batch_default_e_vinte_e_customizavel():
    assert Settings().rerank_batch == 20
    assert Settings(rerank_batch=16).rerank_batch == 16


def test_rerank_batch_le_variavel_ambiente(monkeypatch):
    import importlib
    import epidemai.core.config as cfg_mod
    monkeypatch.setenv("EPIDEMAI_RERANK_BATCH", "16")
    importlib.reload(cfg_mod)
    try:
        assert cfg_mod.Settings().rerank_batch == 16
    finally:
        monkeypatch.delenv("EPIDEMAI_RERANK_BATCH", raising=False)
        importlib.reload(cfg_mod)



def test_rerank_batch_invalido_rejeitado():
    with pytest.raises(ValueError, match="rerank_batch deve ser positivo"):
        Settings(rerank_batch=0)
    with pytest.raises(ValueError, match="rerank_batch deve ser positivo"):
        Settings(rerank_batch=-1)


def test_colbert_rejeitado_como_motor():
    with pytest.raises(ValueError, match="rerank_engine inválido"):
        Settings(rerank_engine="colbert")


def test_dependencias_diretas_declaradas_em_pyproject():
    import tomllib
    from pathlib import Path
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    deps = pyproject["project"]["dependencies"]
    opcionais = pyproject["project"].get("optional-dependencies", {})
    todos = set(deps) | {d for g in opcionais.values() for d in g}
    for pkg in ("openvino", "beautifulsoup4", "lxml"):
        assert any(pkg in d.lower() for d in todos), f"{pkg} ausente"


def test_makefile_nao_contem_caminho_absoluto_de_usuario():
    from pathlib import Path
    makefile = Path("Makefile").read_text(encoding="utf-8")
    assert "/home/" not in makefile
    assert "~/rvenv" not in makefile


def test_configuracao_ruff_ativa_em_pyproject():
    import tomllib
    from pathlib import Path
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert "ruff" in pyproject.get("tool", {})
    regras = pyproject["tool"]["ruff"].get("lint", {}).get("select", [])
    for r in ("E", "F", "B", "SIM", "UP"):
        assert r in regras


def test_configuracao_mypy_ativa_em_pyproject():
    import tomllib
    from pathlib import Path
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert "mypy" in pyproject.get("tool", {})
    mypy = pyproject["tool"]["mypy"]
    assert mypy.get("python_version") == "3.12"
    overrides = mypy.get("overrides", [])
    modulos = {m for o in overrides for m in o.get("module", [])}
    for m in (
        "epidemai.rag.geracao.guard",
        "epidemai.rag.geracao.contexto",
        "epidemai.core.config",
        "epidemai.core.telemetria",
    ):
        assert m in modulos


def test_workflow_ci_configurado_corretamente():
    from pathlib import Path
    ci_file = Path(".github/workflows/ci.yml")
    assert ci_file.is_file(), "ci.yml não existe"
    conteudo = ci_file.read_text(encoding="utf-8")
    assert "astral-sh/setup-uv" in conteudo
    assert "test-fast" in conteudo or 'pytest -m "not slow and not integration"' in conteudo
    assert "ruff" in conteudo
    assert "mypy" in conteudo


def test_caminhos_openvino_desligaveis_por_env(monkeypatch):
    import importlib
    import epidemai.core.config as cfg_mod

    for var in (
        "EPIDEMAI_EMBEDDING_OPENVINO_DIR",
        "EPIDEMAI_PLANEJADOR_ENCODER_OPENVINO_XML",
        "EPIDEMAI_NLU_OPENVINO_XML",
    ):
        monkeypatch.setenv(var, "off")
    importlib.reload(cfg_mod)
    try:
        s = cfg_mod.Settings()
        assert s.embedding_openvino_dir is None
        assert s.planejador_encoder_openvino_xml is None
        assert s.nlu_openvino_xml is None
    finally:
        for var in (
            "EPIDEMAI_EMBEDDING_OPENVINO_DIR",
            "EPIDEMAI_PLANEJADOR_ENCODER_OPENVINO_XML",
            "EPIDEMAI_NLU_OPENVINO_XML",
        ):
            monkeypatch.delenv(var, raising=False)
        importlib.reload(cfg_mod)






