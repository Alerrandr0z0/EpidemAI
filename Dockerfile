# syntax=docker/dockerfile:1
#
# Serviço FastAPI (:8002):
#   docker build --target api .
#
# Decisão: os pesos do LLM (GGUF), os encoders OpenVINO e o índice
# (data/epidemai.db) NÃO entram na imagem — vêm por volume. Bakeá-los deixaria
# o build lento e a imagem irreprodutível fora desta máquina.
#
# O servidor LLM (:8081) roda em serviço separado via `compose.yaml`
# (`jeko/gwenedeg:latest` ou `compose.llama.yaml`).

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/srv/src \
    MALLOC_ARENA_MAX=2 \
    MALLOC_MMAP_THRESHOLD_=131072
WORKDIR /srv

# ------------------------------------------------------------------ API
FROM base AS api
# poppler-utils: pdftotext é de onde sai a página de cada chunk (paginas.py).
# Sem isso a coluna "página" do contexto volta vazia.
RUN apt-get update \
 && apt-get install -y --no-install-recommends poppler-utils \
 && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY src/ ./src/

# O índice padrão do PyPI traz torch+CUDA (~2,5 GB). O extra-index traz só a
# build de CPU, que é o que roda aqui (sem GPU/TPU). O extra `openvino` instala
# o runtime de aceleração do Cross-Encoder em CPU.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[openvino,encoder]"

EXPOSE 8002
# start-period generoso: o primeiro /perguntar carrega os embeddings e paga
# ~4 min quando não há cache. O /health não toca modelo, então responde já.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8002/health', timeout=4).status==200 else 1)"

# --workers 1 é deliberado: o Retriever tem estado (sqlite + vetores) e o
# pipeline tem um lock. Vários workers dariam N cópias de 2 GB de embeddings.
# Escalar exigiria tirar o estado do processo.
CMD ["python", "-m", "uvicorn", "epidemai.http.api:app", \
     "--host", "0.0.0.0", "--port", "8002", "--workers", "1"]