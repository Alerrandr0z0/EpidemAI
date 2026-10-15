# syntax=docker/dockerfile:1
#
# Dois alvos porque LLM e API têm requisitos incompatíveis:
#   docker build --target api  .   serviço FastAPI (:8002)
#   docker build --target llm  .   runtime LiteRT-LM (:8081)
#
# Decisão: os pesos (3,5 GB em ~/.litert-lm/models) NÃO entram na imagem.
# Vêm por volume. Bakeá-los deixaria o build lento e a imagem
# irreprodutível fora desta máquina — e a revisão de arquitetura foi
# justamente para tornar o serviço portável.
#
# O índice (data/epidemai.db) também entra por volume: é estado, e o
# serviço abre em modo somente-leitura.

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/srv/src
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

# O índice padrão do PyPy traz torch+CUDA (~2,5 GB). O extra-index traz só a
# build de CPU, que é o que roda aqui (sem GPU/TPU).
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -e .

EXPOSE 8002
# start-period generoso: o primeiro /perguntar carrega os embeddings e paga
# ~4 min quando não há cache. O /health não toca modelo, então responde já.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8002/health', timeout=4).status==200 else 1)"

# --workers 1 é deliberado: o Retriever tem estado (sqlite + vetores) e o
# pipeline tem um lock. Vários workers dariam N cópias de 2 GB de embeddings.
# Escalar exigiria tirar o estado do processo.
CMD ["python", "-m", "uvicorn", "epidemai.api:app", \
     "--host", "0.0.0.0", "--port", "8002", "--workers", "1"]

# ------------------------------------------------------------------ LLM
FROM base AS llm
# litert_lm 0.18.0 é o mesmo build que roda localmente (llm/lrt). Instalar
# pelo pip em vez de copiar o venv evita o shebang absoluto, que aponta para
# um caminho do meu $HOME e não existe dentro do container.
RUN pip install "litert_lm==0.18.0"

COPY llm/config.json /srv/config.json
# TMPDIR é exigido pelo runtime; sem ele ele cai em /tmp do container.
ENV TMPDIR=/tmp

EXPOSE 8081
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8081/v1/models', timeout=8).status==200 else 1)"

# Invocação por módulo e não pelo console script: o entry point gerado pelo
# pip tem shebang para o python da imagem, mas o caminho é implícito.
#
# --host 0.0.0.0 é OBRIGATÓRIO aqui. O default do litert-lm é 127.0.0.1, que
# dentro do container significa loopback do próprio container: nem o port
# mapping do Docker nem o serviço `api` do compose alcançam (verificado —
# escutava 0100007F:1F91 e ficava inalcançável). No host o default loopback
# está certo; no container, não.
CMD ["python", "-c", "from litert_lm_cli.main import main; import sys; sys.exit(main())", \
     "--config", "/srv/config.json", "serve", "--host", "0.0.0.0", "--port", "8081"]