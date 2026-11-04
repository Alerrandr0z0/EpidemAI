import tomllib
from pathlib import Path


def test_dependencias_opcionais_de_observabilidade_e_memoria_declaradas():
    dados = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    extras = dados["project"]["optional-dependencies"]
    assert any(dep.startswith("opentelemetry-api") for dep in extras["observability"])
    assert any(dep.startswith("opentelemetry-sdk") for dep in extras["observability"])
    assert any(dep.startswith("memray") for dep in extras["profile"])


def test_ci_instala_dependencias_com_lock():
    ci = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "uv sync --locked --all-extras" in ci


def test_profile_memoria_inclui_processos_filhos_e_stack_nativa():
    makefile = Path("Makefile").read_text(encoding="utf-8")
    linha = next(linha for linha in makefile.splitlines() if "memray run" in linha)
    assert "--extra profile" in linha
    assert "--follow-fork" in linha
    assert "--native" in linha


def test_ci_usa_os_mesmos_alvos_de_qualidade_locais():
    ci = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "run: make lint" in ci
    assert "run: make type-check" in ci
    assert "run: make audit" in ci


def test_linux_usa_distribuicao_torch_cpu():
    dados = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    fontes = dados["tool"]["uv"]["sources"]
    assert fontes["torch"]["index"] == "pytorch-cpu"
    assert fontes["torchvision"]["index"] == "pytorch-cpu"
    lock = tomllib.loads(Path("uv.lock").read_text(encoding="utf-8"))
    assert any(p["name"] == "torchvision" and "download.pytorch.org/whl/cpu" in p["source"].get("registry", "") for p in lock["package"])


def test_makefile_usa_python_gerenciado_pelo_projeto():
    makefile = Path("Makefile").read_text(encoding="utf-8")
    assert "PY        ?= uv run --locked --all-extras python" in makefile
