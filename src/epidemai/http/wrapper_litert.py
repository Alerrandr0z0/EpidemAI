#!/home/alerrandro/.litert-lm/lrt/bin/python
"""
WRAPPER DO LiteRT-LM SOBRE A BIBLIOTECA (`litert_lm`)
====================================================

Fronteira de processo, sem servidor HTTP: o script **fala o mesmo protocolo
SSE** que o `litert-lm serve` fala, então trocar de transporte é mudar a
`EPIDEMAI_LLM_URL` (e nada mais). Roda no venv do próprio runtime
(`~/.litert-lm/lrt`, movido para fora do repo), porque é lá que a
`litert_lm` 0.18.0 existe e esse venv não tem
FastAPI (§62.15).

Por que isto existe, em números medidos (§62.13-62.14): o servidor HTTP oficial
paga **+0,49 s por request** que NÃO são do motor — ~0,40 s reconstruindo, a
cada chamada, o FST do tokenizer (262k tokens) e o filtro mel de áudio, mais
~0,09 s de config/template. Nenhuma flag controla isso. Sobre a biblioteca
mesma, esse custo não existe (o tokenizer vive no `Engine`, que nasce uma vez).

O que este wrapper entrega, além do que o servidor faz:

1. **Teto de geração de verdade.** O servidor ignora `max_tokens` do corpo
   (medido: 8, 64 e 900 dão os mesmos 189 tokens). Aqui `max_tokens` limita
   de fato, porque vira `max_output_tokens` da conversa — o que a conversa da
   biblioteca respeita (medido: teto 40 parou em 43 tokens). O caso #15 do
   holdout gerou 7.060 tokens num laço (401,8 s) sem teto; aqui ele é cortado.

2. **Texto byte-idêntico** ao do servidor, para o mesmo prompt. Verificado em
   `exp_wrapper_bitex.py` (§62.18) com sha256 de prompt e de resposta.

3. **Imagem habilitada por padrão (`--sem-midia` desliga, fatia B).** A
   última mensagem pode trazer `image_url` no formato OpenAI; o wrapper valida
   e converte para `image` da lib. O default cria o executor de visão; com
   `--sem-midia` o `Engine` é montado sem ele e request com imagem recebe 400
   antes do stream. Texto puro nos dois modos passa pelo mesmo caminho e
   produz o mesmo texto (gate de sha256 no §67). Áudio saiu do escopo: exigia
   microfone/HTTPS e não era requisito de produto.

Contrato (o mesmo que o cliente já consome — nada muda do lado do app):
POST /v1/chat/completions com `messages`, `max_tokens`, `temperature`, `stream`
e devolve `data: {...}` por token e `data: [DONE]`. Fora do `stream`, devolve o
JSON OpenAI completo.

    ~/.litert-lm/lrt/bin/python src/epidemai/wrapper_litert.py --port 8081

Concorrência: **um request por vez, com fila FIFO e admissão** (§62.27). O
motor é de CPU com poucos threads e o decode é serial por natureza; duas
gerações simultâneas se contenderiam pelos mesmos threads sem ganhar
throughput, e o piso por request foi medido por request (§62.13). A admissão
limita a fila (`--fila-max` aguardando, `--fila-timeout` por item) e recusa o
excedente com 503 **antes do primeiro byte**; sem ela a fila é infinita e
invisível — medido, 3 concorrentes = 53,7 s para o último, o mesmo que 3
sequenciais (§62.17). E `--meta-log` registra a FORMA de cada request (espera,
duração, chars; nunca conteúdo) — é o que precifica a política em produção.
Registrar como limitação consciente, não como
esquecimento.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import json
import queue
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import litert_lm

MODELO_PADRAO = (Path.home()
                 / ".litert-lm/models/gemma-4-E2B-it.litertlm/model.litertlm")
JANELA_PADRAO = 4096

# --- imagem (fatia B) ------------------------------------------------------
# O modelo aceita UMA imagem por conversa (`max_num_images=1`). A validação
# aqui é a última linha de defesa: o front já reduz para JPEG, mas a API é
# pública. Áudio foi retirado do escopo (microfone/HTTPS, formatos por
# navegador e ganho menor que a imagem).
MAX_IMAGEM_BYTES = 6_000_000
TIPOS_IMAGEM = ("image/png", "image/jpeg", "image/webp")
# 8, não 4: o A/B/A/B do `exp_threads_ab.py` deu −0,30 s de TTFT para 8
# threads (texto byte-idêntico), e é com 8 que o wrapper de produção sobe desde
# então — o "carregando" do wrapper.log registra os flags reais. O default
# existe para o dia em que alguém subir o wrapper sem flags.
THREADS_PADRAO = 8
# Admissão da fila (§62.27). Profundidade 4 e timeout de 120 s: o maior request
# medido no motor é ~15 s, então 4 aguardando = pior espera de ~60 s, e o
# timeout é a rede para o caso patológico (não o limite que age primeiro).
# Flags, não contrato: tuning é por deployment; o default só precisa ser seguro.
FILA_MAX_PADRAO = 4
FILA_TIMEOUT_PADRAO = 120.0
try:
    # runtime mora no $HOME, fora do repo (movido 2026-10-20)
    META_PADRAO = Path.home() / ".litert-lm" / "wrapper_meta.jsonl"
except IndexError:
    # container: /srv/wrapper_litert.py → só 2 níveis; o volume ./data
    # está em /srv/data, e o CMD passa --meta-log explicitamente
    META_PADRAO = Path("/srv/data/wrapper_meta.jsonl")


# --------------------------------------------------------------------------
# Motor: uma instância, nascida no boot, viva até o fim. É aqui que morre o
# custo por request do servidor oficial.
# --------------------------------------------------------------------------
class Motor:
    def __init__(self, modelo: str, janela: int, threads: int, mtp: bool,
                 midia: bool = True):
        litert_lm.set_min_log_severity(litert_lm.LogSeverity.ERROR)
        # O default é COM imagem (fatia B): o custo medido é memória (~150 MB),
        # sem latência mensurável no texto. `--sem-midia` monta o Engine
        # EXATAMENTE como antes: nenhum executor de visão é criado. Com imagem,
        # o backend usa os mesmos threads do texto e `max_num_images=1` (o
        # bundle tem um encoder de imagem; o teste de viabilidade leu uma).
        extras = {}
        if midia:
            extras = {
                "vision_backend": litert_lm.Backend.CPU(thread_count=threads),
                "max_num_images": 1,
            }
        self._engine = litert_lm.Engine(
            str(modelo),
            backend=litert_lm.Backend.CPU(thread_count=threads),
            max_num_tokens=janela,
            enable_speculative_decoding=mtp,
            **extras,
        )
        self.midia = midia
        # Conversa ATIVA — só existe uma por vez (a fila serializa). É por essa
        # referência que o cancelamento (Abandonado) alcança a lib.
        self._conv = None

    def abandonar(self) -> None:
        """`Conversation.cancel_process()` da lib: encerra a geração em curso
        pelo lado C++ (o laço de consumo recebe o erro "CANCELLED" e sai sem
        exceção). Levanta Abandonado SOZINHO não basta: sair do gerador fecha
        a conversa via `__exit__` -> `conversation_delete`, e esse delete
        bloqueia até o C++ terminar — medido (2026-10-20): motor_s 47,98 na
        resposta abandonada contra 49,58 na completa, quase idêntico. Com
        `cancel_process()` antes, o deleteherda um processo já cancelado.
        """
        conv = self._conv
        if conv is not None:
            try:
                conv.cancel_process()
            except Exception:  # noqa: BLE001 - cancelar não pode derrubar
                pass

    def responder(self, mensagens: list[dict], max_tokens: int,
                  temperature: float) -> str:
        return "".join(self.stream(mensagens, max_tokens, temperature))

    def stream(self, mensagens: list[dict], max_tokens: int, temperature: float):
        """Itera o texto como o modelo o produz (mesma forma do cliente atual).

        A composição do prompt é o ponto que não pode vacilar: o servidor
        oficial renderiza a lista INTEIRA com o template do motor. Aqui o
        histórico (inclusive o `system`) vai em `messages=` e **só a última
        mensagem de usuário** é enviada — mandar a lista inteira E a última
        mensagem duplicaria a pergunta no template.
        """
        prefixo, ultima = _dividir(mensagens)
        # `temperature` EXPLICITO, porque o cliente manda 0,1 e o servidor
        # oficial o aplica. Deixar de fora usaria o default do motor — que não
        # é 0,1 — e a amostragem divergiria: o texto sairia diferente. A
        # identidade byte-a-byte depende de declarar o mesmo sampler.
        sampler = litert_lm.SamplerConfig(temperature=temperature)
        with self._engine.create_conversation(
            messages=prefixo, max_output_tokens=max_tokens,
            sampler_config=sampler,
        ) as conv:
            self._conv = conv
            try:
                for chunk in conv.send_message_async(ultima):
                    for item in chunk.get("content", []):
                        if item.get("type") == "text" and item["text"]:
                            yield item["text"]
            finally:
                self._conv = None

    def fechar(self) -> None:
        try:
            self._engine.close()
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------------
# Imagem: content parts OpenAI -> formato da litert_lm.
#
# O wrapper fala o mesmo protocolo do servidor oficial, então a entrada é
# OpenAI (`image_url`). A lib espera `{"type":"image","blob":"<base64>"}` —
# o `blob` é a string base64, como o teste de viabilidade passou.
# --------------------------------------------------------------------------
def _texto_de(content) -> str:
    """Só o texto de um content string ou lista de partes OpenAI."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            p.get("text") or "" for p in content
            if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _contar_imagens(mensagens: list[dict]) -> int:
    """Conta imagens em qualquer mensagem (para o gate do --sem-midia)."""
    n_img = 0
    for m in mensagens:
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for parte in content:
            if isinstance(parte, dict) and parte.get("type") == "image_url":
                n_img += 1
    return n_img


def _base64_valido(dados: str, limite: int, rotulo: str) -> bytes:
    try:
        bruto = base64.b64decode(dados, validate=True)
    except (binascii.Error, ValueError) as e:
        raise ValueError(f"{rotulo}: base64 inválido") from e
    if not bruto:
        raise ValueError(f"{rotulo}: vazio")
    if len(bruto) > limite:
        raise ValueError(f"{rotulo}: {len(bruto)} bytes (máx {limite})")
    return bruto


def _validar_imagem(dados: str, media_type: str) -> str:
    bruto = _base64_valido(dados, MAX_IMAGEM_BYTES, "imagem")
    if bruto.startswith(b"\x89PNG\r\n\x1a\n"):
        real = "image/png"
    elif bruto.startswith(b"\xff\xd8\xff"):
        real = "image/jpeg"
    elif bruto[:4] == b"RIFF" and bruto[8:12] == b"WEBP":
        real = "image/webp"
    else:
        raise ValueError("imagem: formato não reconhecido (PNG, JPEG ou WebP)")
    if media_type and media_type != real:
        raise ValueError(
            f"imagem: media_type {media_type!r} não bate com o conteúdo {real!r}")
    return dados


def _partes_litert(partes: list) -> tuple[str, list[dict]]:
    """Converte content parts OpenAI em (texto, partes de mídia da lib)."""
    textos: list[str] = []
    midia: list[dict] = []
    for parte in partes:
        if not isinstance(parte, dict):
            raise ValueError("content: cada parte precisa ser um objeto")
        tipo = parte.get("type")
        if tipo == "text":
            textos.append(str(parte.get("text") or ""))
        elif tipo == "image_url":
            imagem = parte.get("image_url")
            url = imagem.get("url") if isinstance(imagem, dict) else imagem
            if not isinstance(url, str) or not url.startswith("data:"):
                raise ValueError("imagem: image_url precisa ser data: URL")
            cabecalho, _, dados = url.partition(",")
            if not dados or ";base64" not in cabecalho:
                raise ValueError("imagem: data: URL sem base64")
            media_type = cabecalho[len("data:"):].split(";", 1)[0]
            if media_type not in TIPOS_IMAGEM:
                raise ValueError(f"imagem: media_type não suportado: {media_type}")
            midia.append({"type": "image",
                          "blob": _validar_imagem(dados, media_type)})
        elif tipo == "input_audio":
            raise ValueError("áudio não é suportado; use uma imagem")
        else:
            raise ValueError(f"content: tipo de parte não suportado: {tipo!r}")
    texto = "\n".join(t for t in textos if t).strip()
    if not texto:
        raise ValueError("imagem precisa acompanhar uma pergunta textual")
    if sum(1 for m in midia if m["type"] == "image") > 1:
        raise ValueError("no máximo uma imagem por mensagem")
    return texto, midia


def _dividir(mensagens: list[dict]) -> tuple[list[dict], str | dict]:
    """Separa o prompt em (histórico para o preface, mensagem nova).

    Regra do servidor: a última mensagem é a do usuário com a pergunta; todo o
    resto (system + turnos anteriores) é histórico. O template do motor
    renderiza as duas partes na mesma ordem, então o prompt final é idêntico
    ao que o `litert-lm serve` monta — que é o que o teste byte-a-byte confere.

    Texto puro continua voltando como **string**: é o caminho que o teste
    byte-a-byte protege e ele não pode mudar. Só quando há imagem a mensagem
    nova vira o mapping `{"role":"user","content":[partes]}`, que é a forma
    que a lib aceita para imagem (medida no teste de viabilidade).
    """
    if not mensagens or mensagens[-1].get("role") != "user":
        raise ValueError("o prompt precisa terminar com mensagem de usuário")
    prefixo = mensagens[:-1]
    for m in prefixo:
        if not isinstance(m.get("content"), str):
            raise ValueError("mídia só é aceita na última mensagem")
    ultima = mensagens[-1].get("content", "")
    if isinstance(ultima, str):
        return prefixo, ultima
    if not isinstance(ultima, list):
        raise ValueError("content precisa ser texto ou lista de partes")
    texto, midia = _partes_litert(ultima)
    if not midia:
        return prefixo, texto
    return prefixo, {"role": "user",
                     "content": [{"type": "text", "text": texto}, *midia]}


# --------------------------------------------------------------------------
# Log de metadados de forma (§62.25) — mesma regra do telemetria.py da API:
# NUNCA conteúdo. Do lado do motor o que interessa é a espera na fila e a
# duração de geração: é o que precifica a admissão (§62.27) em produção.
# --------------------------------------------------------------------------
_meta_lock = threading.Lock()


def registrar_meta(caminho: Path | None, **campos) -> None:
    """Uma linha JSONL por request. Falha de log nunca derruba request."""
    if caminho is None:
        return
    try:
        linha = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **campos}
        with _meta_lock:
            caminho.parent.mkdir(parents=True, exist_ok=True)
            with caminho.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(linha, ensure_ascii=False) + "\n")
    except Exception as e:  # noqa: BLE001
        print(f"wrapper: falha no log de metadados: {e}", flush=True)


def _meta(mensagens: list[dict], max_tokens: int, stream: bool) -> dict:
    """A FORMA do prompt: mensagens, chars e quantas imagens — o conteúdo fica
    de fora, mesma regra do telemetria.py."""
    n_img = _contar_imagens(mensagens)
    return {"n_msgs": len(mensagens),
            "prompt_chars": sum(len(_texto_de(m.get("content")))
                                for m in mensagens),
            "n_imagens": n_img,
            "max_tokens": max_tokens, "stream": stream, "chars": 0}


# --------------------------------------------------------------------------
# Fila: um request por vez, com admissão (§62.27). Sem admissão a fila é
# infinita e invisível: com N clientes o enésimo espera (N-1) x T sem saber e
# ninguém recusa — medido, 3 concorrentes = 53,7 s para o último, o mesmo que
# 3 sequenciais (§62.17). A admissão não acelera nada: torna a espera limitada
# e explícita (503 na hora) e converte "mais clientes do que aguenta" em erro
# rápido, não em fila silenciosa.
# --------------------------------------------------------------------------
class FilaRecusada(Exception):
    """Trabalho recusado pela admissão: fila cheia ou expirado na espera."""


class Abandonado(Exception):
    """O cliente desconectou no meio do stream.

    O handler lança este sinal ** dentro ** do gerador de consumo
    (`fluxo.throw(Abandonado)`), que marca `t["abandonado"]`; o trabalho na
    fila faz o mesmo dentro do laço de geração — e sair do `for p in
    motor.stream(...)`, por exceção, desce o `with create_conversation(...)`
    de `Motor.stream`, fechando a conversa cedo. O trecho honesto está em
    `Motor.stream`: se o `__exit__` da conversa não devolver o motor
    prontamente (comportamento da lib, não do wrapper), o tempo do motor
    continua pago — o que o abandono garante é só o fim da fila de pedaços
    órfã e o registro honesto no meta log.
    """


class Fila:
    def __init__(self, max_espera: int = FILA_MAX_PADRAO,
                 timeout_s: float = FILA_TIMEOUT_PADRAO,
                 meta_log: Path | None = None):
        self._q: "queue.Queue[dict | None]" = queue.Queue()
        self._max = max_espera
        self._timeout = timeout_s
        self._meta_log = meta_log
        self._lock = threading.Lock()
        # Requests AGUARDANDO — não conta o que está rodando. É o número que a
        # admissão limita, porque a espera é o que o enésimo cliente paga.
        self._esperando = 0

    def pedir(self, trabalho: dict | None) -> None:
        """Veredito SÍNCRONO: entra na fila ou levanta FilaRecusada agora.

        Síncrono é o ponto: recusar depois obrigaria a responder 200 e cortar
        o corpo — o cliente veria stream truncado em vez de 503.

        `None` é o sentinela de encerramento do `main()`: passa direto, não é
        request e não ocupa slot.
        """
        if trabalho is None:
            self._q.put(None)
            return
        with self._lock:
            if self._esperando >= self._max:
                registrar_meta(self._meta_log, recusado="cheia",
                               esperando=self._esperando,
                               **(trabalho.get("meta") or {}))
                raise FilaRecusada(
                    f"fila cheia: {self._esperando} aguardando (máx {self._max})")
            self._esperando += 1
            trabalho["t0"] = time.monotonic()
            self._q.put(trabalho)

    def rodar(self, motor: Motor) -> None:
        while True:
            trabalho = self._q.get()
            if trabalho is None:
                return
            with self._lock:
                self._esperando -= 1
            espera = time.monotonic() - trabalho["t0"]
            if espera > self._timeout:
                # expirou NA fila: não roda o motor, o cliente recebe o erro
                trabalho["erro"](FilaRecusada(
                    f"timeout na fila: esperou {espera:.1f}s "
                    f"(máx {self._timeout:.0f}s)"))
                registrar_meta(self._meta_log, recusado="timeout",
                               espera_s=round(espera, 2),
                               **(trabalho.get("meta") or {}))
                continue
            inicio = time.monotonic()
            try:
                trabalho["fn"](motor, trabalho)
            except Exception as e:  # noqa: BLE001
                trabalho["erro"](e)
            registrar_meta(self._meta_log,
                           espera_s=round(espera, 2),
                           motor_s=round(time.monotonic() - inicio, 2),
                           **(trabalho.get("meta") or {}))


# --------------------------------------------------------------------------
# HTTP: o mesmo protocolo do servidor oficial.
# --------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    motor: Motor          # injetado pelo servidor
    fila: Fila
    midia: bool = True    # padrão; --sem-midia desliga o gate de imagem
    protocolo_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # access log curto, no stderr
        print(f"{self.address_string()} {fmt % args}", flush=True)

    def _json(self, obj: dict, code: int = 200) -> None:
        corpo = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(corpo)))
        self.end_headers()
        self.wfile.write(corpo)

    def _escrever_delta(self, texto: str, modelo: str) -> None:
        self.wfile.write(
            ("data: " + json.dumps(
                {"choices": [{"delta": {"content": texto}}],
                 "model": modelo}, ensure_ascii=False) + "\n\n")
            .encode("utf-8"))
        self.wfile.flush()

    def do_GET(self):  # noqa: N802
        if self.path.rstrip("/") == "/v1/models":
            self._json({"object": "list", "data": [
                {"id": MODELO_PADRAO.stem, "object": "model"}]})
        else:
            self._json({"error": "rota desconhecida"}, 404)

    def _ler_requisicao_chat(self) -> tuple[list, int, float, bool, str] | None:
        """Lê e valida o corpo de `/v1/chat/completions`, respondendo erro quando inválido."""
        if self.path.rstrip("/") != "/v1/chat/completions":
            self._json({"error": "rota desconhecida"}, 404)
            return None
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        mensagens = req.get("messages") or []
        max_tokens = int(req.get("max_tokens") or 900)
        temperatura = float(req.get("temperature", 0.1))
        stream = bool(req.get("stream"))
        modelo = req.get("model") or MODELO_PADRAO.stem
        if not mensagens:
            self._json({"error": "messages vazio"}, 400)
            return None

        # Imagem: valida ANTES de enfileirar e antes dos headers. Com
        # `--sem-midia` o Engine nem tem o executor de visão — aceitar aqui
        # daria 500 no meio da geração. Base64/formato também são checados
        # agora, para o cliente receber 400 em vez de stream quebrado.
        n_img = _contar_imagens(mensagens)
        if n_img and not self.midia:
            self._json({"error": "imagem desabilitada; remova --sem-midia do "
                                 "wrapper"}, 400)
            return None
        try:
            _dividir(mensagens)
        except ValueError as e:
            self._json({"error": str(e)}, 400)
            return None
        return mensagens, max_tokens, temperatura, stream, modelo

    def _entregar_delta_stream(self, fluxo, texto: str, modelo: str) -> bool:
        """Escreve um pedaço; `False` = o cliente se foi no meio.

        Antes da desconexão ser detectada, o trabalho na fila continuava gerando
        para uma fila sem consumidor até o fim — tempo de motor pago por zero retorno,
        e o request seguinte esperando atrás dele. O `throw` marca o abandono e o
        trabalho sai do laço de geração (ver `_gerar_stream`).
        """
        try:
            self._escrever_delta(texto, modelo)
        except (BrokenPipeError, ConnectionResetError, ConnectionError, OSError):
            try:
                fluxo.throw(Abandonado)
            except StopIteration:   # gerador já tinha terminado
                pass
            return False
        return True

    def _responder_stream(
        self, mensagens: list, max_tokens: int, temperatura: float, modelo: str
    ) -> None:
        """Enfileira geração SSE garantindo admissão antes do envio de headers."""
        # A admissão decide ANTES do primeiro byte — com os headers já
        # enviados, um 503 não é mais possível (§62.27).
        try:
            fluxo = self._gerar_stream(mensagens, max_tokens, temperatura)
            primeiro = next(fluxo)
        except FilaRecusada as e:
            self._json({"error": str(e)}, 503)
            return
        except StopIteration:
            primeiro = None
        except Exception as e:  # noqa: BLE001 - motor caiu antes do 1º byte
            self._json({"error": f"motor: {e}"}, 500)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        completo = True
        if primeiro is not None:
            completo = self._entregar_delta_stream(fluxo, primeiro, modelo)
        if completo:
            for texto in fluxo:
                if not self._entregar_delta_stream(fluxo, texto, modelo):
                    completo = False
                    break
        if completo:
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    def _responder_sincrono(
        self, mensagens: list, max_tokens: int, temperatura: float, modelo: str
    ) -> None:
        """Executa geração síncrona em fila e retorna JSON OpenAI-compatível."""
        try:
            texto = self._gerar(mensagens, max_tokens, temperatura)
        except FilaRecusada as e:
            self._json({"error": str(e)}, 503)
            return
        except Exception as e:  # noqa: BLE001
            self._json({"error": f"motor: {e}"}, 500)
            return
        self._json({"id": "wrapper", "object": "chat.completion",
                    "model": modelo, "choices": [{"index": 0,
                    "message": {"role": "assistant",
                                "content": texto},
                    "finish_reason": "stop"}]})

    def do_POST(self):  # noqa: N802
        dados = self._ler_requisicao_chat()
        if dados is None:
            return
        mensagens, max_tokens, temperatura, stream, modelo = dados
        if stream:
            self._responder_stream(mensagens, max_tokens, temperatura, modelo)
        else:
            self._responder_sincrono(mensagens, max_tokens, temperatura, modelo)

    def _gerar_stream(self, mensagens, max_tokens, temperatura):
        """Enfileira (com admissão) e repassa os pedaços conforme chegam.

        `pedir` pode levantar FilaRecusada — e é por isso que o chamador
        consome o primeiro item ANTES de mandar os headers (§62.27).

        Abandono (desconexão): o handler lança `Abandonado` ** dentro ** do
        gerador via `fluxo.throw(...)`, que marca `t["abandonado"]`; o
        trabalho na fila re-checa a marca a cada pedaço e sai do laço de
        geração — fechando a conversa do motor cedo (ver `Abandonado`).
        """
        pedacos: "queue.Queue[str | None | Exception]" = queue.Queue()
        meta = _meta(mensagens, max_tokens, True)

        def trabalho(motor: Motor, t: dict) -> None:
            n = 0
            try:
                for p in motor.stream(mensagens, max_tokens, temperatura):
                    if t.get("abandonado"):
                        motor.abandonar()   # cancel_process da lib
                        raise Abandonado    # fecha a conversa e marca o meta
                    n += len(p)
                    t["meta"]["chars"] = n
                    pedacos.put(p)
                pedacos.put(None)
            except Abandonado:
                t["meta"]["abandonado"] = True
            except Exception as e:  # noqa: BLE001
                pedacos.put(e)

        t: dict = {"fn": trabalho, "erro": lambda e: pedacos.put(e),
                   "meta": meta}
        self.fila.pedir(t)
        while True:
            item = pedacos.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            try:
                yield item
            except Abandonado:
                # o handler detectou desconexão: o resto do fluxo não tem
                # mais quem leia. Marcar e sair — o trabalho vê a marca no
                # próximo pedaço e solta o motor.
                t["abandonado"] = True
                return

    def _gerar(self, mensagens, max_tokens, temperatura) -> str:
        # Limitação consciente: aqui não há writes até o fim do trabalho, o
        # que torna a desconexão indetectável — o handler thread espera o
        # motor terminar mesmo com o cliente ido (§ Abandonado).
        resultado: "queue.Queue[str | Exception]" = queue.Queue()
        meta = _meta(mensagens, max_tokens, False)

        def trabalho(motor: Motor, t: dict) -> None:
            try:
                texto = motor.responder(mensagens, max_tokens, temperatura)
                t["meta"]["chars"] = len(texto)
                resultado.put(texto)
            except Exception as e:  # noqa: BLE001
                resultado.put(e)

        self.fila.pedir({"fn": trabalho, "erro": lambda e: resultado.put(e),
                         "meta": meta})
        item = resultado.get()
        if isinstance(item, Exception):
            raise item
        return item


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default=str(MODELO_PADRAO))
    ap.add_argument("--host", default="127.0.0.1",
                    help="onde escutar; em container use 0.0.0.0")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--janela", type=int, default=JANELA_PADRAO)
    ap.add_argument("--threads", type=int, default=THREADS_PADRAO)
    ap.add_argument("--sem-mtp", action="store_true")
    # Imagem é o padrão. `--midia` fica como alias antigo (sem efeito) para
    # não quebrar scripts/CMD que ainda o passam; o jeito de desligar é
    # `--sem-midia`, que monta o Engine sem vision_backend.
    grupo_midia = ap.add_mutually_exclusive_group()
    grupo_midia.add_argument("--sem-midia", action="store_true",
                             help="desativa imagem (Engine sem vision_backend); "
                                  "o padrão é habilitada")
    grupo_midia.add_argument("--midia", action="store_true",
                             help=argparse.SUPPRESS)
    ap.add_argument("--fila-max", type=int, default=FILA_MAX_PADRAO,
                    help="máximo de requests AGUARDANDO (não conta o em "
                         "execução); o excedente recebe 503 na hora")
    ap.add_argument("--fila-timeout", type=float, default=FILA_TIMEOUT_PADRAO,
                    help="segundos máximos NA fila; acima disso o item expira "
                         "sem rodar o motor")
    ap.add_argument("--meta-log", default=str(META_PADRAO),
                    help="JSONL de forma por request; vazio desliga")
    args = ap.parse_args()

    midia = not args.sem_midia
    print(f"wrapper: carregando {args.modelo} "
          f"(janela {args.janela}, threads {args.threads}, "
          f"mtp {not args.sem_mtp}, imagem {midia}) ...", flush=True)
    motor = Motor(args.modelo, args.janela, args.threads, not args.sem_mtp,
                  midia=midia)
    fila = Fila(max_espera=args.fila_max, timeout_s=args.fila_timeout,
                meta_log=Path(args.meta_log) if args.meta_log else None)
    Handler.motor = motor
    Handler.fila = fila
    Handler.midia = midia
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)

    # A fila roda numa thread; o servidor HTTP em outra. O motor é o gargalo e
    # a fila o serializa.
    t = threading.Thread(target=fila.rodar, args=(motor,), daemon=True)
    t.start()

    # 🔴 Shutdown sem deadlock (medido, 2026-10-18). A primeira versão chamava
    # `httpd.shutdown()` DENTRO do handler de SIGTERM, na mesma thread que
    # estava em `serve_forever()`: `shutdown()` espera `serve_forever` terminar,
    # e `serve_forever` não pode rodar porque a thread está presa no handler.
    # O processo não morria — ficava segurando a porta 8081 e os experimentos
    # só seguiam porque o `parar()` deles tem SIGKILL de fallback depois de
    # 30 s. Agora o handler só marca o evento, e quem chama `shutdown()` é a
    # thread principal, fora do `serve_forever`.
    para = threading.Event()

    def ao_parar(*_):
        para.set()

    signal.signal(signal.SIGTERM, ao_parar)
    signal.signal(signal.SIGINT, ao_parar)
    servidor = threading.Thread(target=httpd.serve_forever, daemon=True)
    servidor.start()
    print(f"wrapper: no ar em {args.host}:{args.port}", flush=True)
    print(f"wrapper: fila máx {args.fila_max} aguardando · timeout "
          f"{args.fila_timeout:.0f}s · meta {args.meta_log or 'off'}", flush=True)
    try:
        para.wait()
        print("wrapper: encerrando", flush=True)
        httpd.shutdown()
    finally:
        fila.pedir(None)
        motor.fechar()


if __name__ == "__main__":
    main()