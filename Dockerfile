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
#
# LLM: em produção o serviço usa o wrapper (src/epidemai/http/wrapper_litert.py),
# não o `litert-lm serve` oficial — o oficial paga +0,49 s/request e ignora
# `max_tokens` (§62.17, §62.18). O wrapper roda no mesmo venv do runtime
# (`~/.litert-lm/lrt`) e fala o mesmo protocolo SSE, então a troca é transparente
# para o cliente. O container usa 4 threads (cpus: 4.0) e --host 0.0.0.0
# (o default loopback é só para o host, §Dockerfile).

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

# ------------------------------------------------------------------ LLM
FROM base AS llm
# litert_lm 0.18.0 é o mesmo build que roda localmente (~/.litert-lm/lrt). Instalar
# pelo pip em vez de copiar o venv evita o shebang absoluto, que aponta para
# um caminho do meu $HOME e não existe dentro do container.
RUN pip install "litert_lm==0.18.0"

COPY llm/config.json /srv/config.json
COPY src/epidemai/http/wrapper_litert.py /srv/wrapper_litert.py
# TMPDIR é exigido pelo runtime; sem ele ele cai em /tmp do container.
ENV TMPDIR=/tmp

EXPOSE 8081
# /v1/models responde antes do engine existir, então o healthcheck não prova
# que o modelo carregou; é só liveness. A carga real acontece no 1º request.
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8081/v1/models', timeout=8).status==200 else 1)"

# O wrapper roda no venv do runtime no host, mas aqui o python da imagem já
# tem litert_lm (pip). O wrapper fala o mesmo protocolo SSE que o servidor
# oficial, então a troca é transparente para o cliente.
#
# --host 0.0.0.0: o default loopback é só para o host (ver o original).
# --threads 4: o container tem cpus: 4.0; 8 threads seria oversubscription.
# --fila-max 4 --fila-timeout 120: admissão (§62.27).
# --meta-log /srv/data/wrapper_meta.jsonl: persistido no volume ./data.
# Imagem é o padrão (fatia B, só imagem): vision_backend no Engine. O texto
# continua no mesmo caminho; o A/B mediu TTFT/total dentro do ruído e +~150 MB
# de RSS. `--sem-midia` desliga para A/B ou deployment com pouca memória; aí
# request com imagem recebe 400 antes do stream. Áudio saiu do escopo
# (microfone/HTTPS e ganho menor).
RUN mkdir -p /srv/llm
CMD ["python", "/srv/wrapper_litert.py", \
     "--host", "0.0.0.0", "--port", "8081", \
     "--janela", "4096", "--threads", "4", \
     "--fila-max", "4", "--fila-timeout", "120", \
     "--meta-log", "/srv/data/wrapper_meta.jsonl"]