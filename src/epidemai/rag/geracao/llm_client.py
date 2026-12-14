"""
CLIENTE DO LLM
==============
Fala HTTP com o servidor OpenAI-compatible local (gwenedeg/llama-server) em :8081.
Quem monta o prompt é quem sabe o que foi recuperado. O LLM é uma dependência
do serviço, como um banco: o EpidemAI não o sobe, só o chama.

O timeout default é generoso (600 s) porque a geração em CPU é lenta. O tempo
total depende principalmente do número de tokens gerados mais o prefill;
comparar duas chamadas sem controlar o tamanho da resposta não mede nada.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

import httpx

from epidemai.core.config import Settings, settings

log = logging.getLogger(__name__)

# Teto de geração por resposta (700 tokens): fica acima da maior resposta
# legítima medida (607 tokens, com folga de 1,15x) e limita caudas
# degeneradas de repetição.
MAX_TOKENS_NOMINAL = 700

# Maior resposta legítima medida, em tokens exatos. Existe para caracterização
# verificar que o teto continua acima dela.
MAIOR_RESPOSTA_LEGITIMA_TOK = 607

# --- orçamento de tokens do prompt ----------------------------------------
# A janela do servidor cobre PROMPT e RESPOSTA juntos. O caminho de produção
# limita contexto (contexto.ORCAMENTO_CARACTERES) + instruções + pergunta
# (api.Mensagem), exceto histórico longo; por isso `_cortar_historico`
# descarta os turnos mais antigos antes de estourar o limite.
JANELA_SERVIDOR_TOKENS = 4096
RESERVA_GERACAO_TOKENS = 1024        # >= 637 = maior resposta legítima medida
LIMITE_PROMPT_TOKENS = JANELA_SERVIDOR_TOKENS - RESERVA_GERACAO_TOKENS
TOKENS_MIDIA_IMAGEM = 512
# Estimativa conservadora de chars/token usada como fallback quando `cfg.llm_chars_por_token`
# não é informado explicitamente pelo chamador.
CHARS_POR_TOKEN = 3.4


def tokens_estimados(texto: str, chars_por_token: float = CHARS_POR_TOKEN) -> int:
    """Tokens por estimativa conservadora (para cima). Ver CHARS_POR_TOKEN."""
    return int(len(texto) / chars_por_token) + 1


def tokens_do_prompt(mensagens: list[dict], chars_por_token: float = CHARS_POR_TOKEN) -> int:
    """Tokens estimados do prompt inteiro — o número que o corte usa.

    Content pode ser string (histórico e texto puro) ou lista de partes
    OpenAI (a última mensagem com imagem). Cada imagem soma um valor fixo
    conservador; o texto continua sendo estimado por chars.
    """
    textos: list[str] = []
    n_img = 0
    for m in mensagens:
        content = m.get("content")
        if isinstance(content, str):
            textos.append(content)
        elif isinstance(content, list):
            for parte in content:
                if not isinstance(parte, dict):
                    continue
                if parte.get("type") == "text":
                    textos.append(parte.get("text") or "")
                elif parte.get("type") == "image_url":
                    n_img += 1
    return (tokens_estimados("\n".join(textos), chars_por_token=chars_por_token)
            + n_img * TOKENS_MIDIA_IMAGEM)


def _cortar_historico(
    mensagens: list[dict], limite: int, chars_por_token: float = CHARS_POR_TOKEN
) -> int:
    """Descarta o histórico mais ANTIGO até o prompt caber em `limite`.

    Corta em pares (usuário+assistente) quando o par está na frente, para não
    deixar um turno do assistente órfão. Nunca toca na mensagem 0 (system)
    nem na última (a pergunta com o contexto recuperado): são as duas que
    definem a tarefa. Devolve quantas mensagens saíram.
    """
    cortadas = 0
    while len(mensagens) > 2 and tokens_do_prompt(mensagens, chars_por_token=chars_por_token) > limite:
        n = 2 if (len(mensagens) > 3 and mensagens[1]["role"] == "user"
                  and mensagens[2]["role"] == "assistant") else 1
        del mensagens[1:1 + n]
        cortadas += n
    return cortadas


class LlmIndisponivel(RuntimeError):
    """O servidor LLM não respondeu a tempo ou não está no ar."""


class LlmClient:
    def __init__(self, cfg: Settings | None = None):
        self.cfg = cfg or settings
        self.modelo = self.cfg.llm_model

    def disponivel(self, timeout: float = 5.0) -> bool:
        """Probe barato para o /status. Não carrega modelo nem infere."""
        try:
            r = httpx.get(f"{self.cfg.llm_url}/models", timeout=timeout)
            return r.status_code == 200
        except Exception:  # noqa: BLE001 - probe nunca deve derrubar o status
            return False

    def chat_stream(self, mensagens: list[dict], max_tokens: int = MAX_TOKENS_NOMINAL,
                    *, deadline: float | None = None):
        """Itera o texto conforme o modelo o produz.

        Por que (§54): com `stream: False` o cliente espera a resposta inteira
        e o usuário fica olhando uma tela vazia durante a geração — trabalho
        real, só não entregue.

        Remedido no caminho de produção em 2026-10-17 (o prefill de "~2,7 s"
        que este docstring citava era de outro contexto; ver a nota em
        `pipeline.responder_stream`):

            prefill até o 1º token        3,9-5,8 s
            1º token, do POST            5,1-7,0 s
            ganho percebido vs não-stream 3,4-5,2 s

        O SSE OpenAI-compatible manda `data: {...}` e termina com `data: [DONE]`.
        Cada chunk vem em `choices[0].delta.content` — pode ser string vazia
        no primeiro (role) e None no fim. Devolve string (não delta) para o
        consumidor acumular.
        """
        try:
            yield from self._chat_stream_http(mensagens, max_tokens, deadline)
        except httpx.HTTPError as exc:
            raise LlmIndisponivel(f"falha de transporte do LLM: {type(exc).__name__}") from exc

    def _chat_stream_http(self, mensagens: list[dict], max_tokens: int,
                          deadline: float | None = None):
        timeout = self.cfg.llm_timeout
        if deadline is not None:
            timeout = min(timeout, deadline - time.monotonic())
            if timeout <= 0:
                raise LlmIndisponivel("prazo total do LLM excedido")
        payload: dict[str, Any] = {
            "model": self.modelo,
            "messages": mensagens,
            "max_tokens": max_tokens,
            "temperature": getattr(self.cfg, "llm_temperature", 0.1),
            "stream": True,
        }
        if getattr(self.cfg, "llm_top_k", None) is not None:
            payload["top_k"] = self.cfg.llm_top_k
        if getattr(self.cfg, "llm_top_p", None) is not None:
            payload["top_p"] = self.cfg.llm_top_p
        if getattr(self.cfg, "llm_repeat_penalty", None) is not None:
            payload["repeat_penalty"] = self.cfg.llm_repeat_penalty
        if getattr(self.cfg, "llm_presence_penalty", None) is not None:
            payload["presence_penalty"] = self.cfg.llm_presence_penalty
        if getattr(self.cfg, "llm_enable_thinking", None) is not None:
            payload["chat_template_kwargs"] = {
                "enable_thinking": bool(self.cfg.llm_enable_thinking)
            }
        if getattr(self.cfg, "llm_grammar_gbnf", False) and getattr(
            self.cfg, "llm_quote_before_answer", False
        ):
            from .contexto import GRAMATICA_QUOTE_BEFORE_ANSWER

            payload["grammar"] = GRAMATICA_QUOTE_BEFORE_ANSWER
        with httpx.stream(
            "POST", f"{self.cfg.llm_url}/chat/completions",
            json=payload,
            timeout=timeout,
        ) as r:
            if r.status_code != 200:
                r.read()
                raise LlmIndisponivel(f"LLM devolveu {r.status_code}: {r.text[:200]}")
            for linha in r.iter_lines():
                if deadline is not None and time.monotonic() >= deadline:
                    raise LlmIndisponivel("prazo total do LLM excedido")
                if not linha or not linha.startswith("data: "):
                    continue
                corpo = linha[6:].strip()
                if corpo == "[DONE]":
                    return
                try:
                    delta = json.loads(corpo)["choices"][0]["delta"].get("content")
                except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                    continue
                if delta:
                    yield delta
            raise LlmIndisponivel("stream do LLM terminou sem [DONE]")

    def chat(self, mensagens: list[dict], max_tokens: int = MAX_TOKENS_NOMINAL,
             *, deadline: float | None = None) -> str:
        """Resposta completa. Acumula o stream — mesma saída, metade da espera
        percebida. Fica aqui (e não só o stream) porque o resto do sistema e os
        experimentos medidos (§51, e2e) consomem string."""
        partes = [p for p in self.chat_stream(mensagens, max_tokens, deadline=deadline)]
        return "".join(partes)



# Marcador que `montar_mensagens` usa para separar o contexto recuperado da
# pergunta do usuário. É um formato NOSSO, e é o que permite desmontá-lo.
MARCA_PERGUNTA = "\n\nPergunta: "


def _sem_contexto_recuperado(content: str) -> str:
    """Só a pergunta, de uma mensagem que carrega o bloco `Contexto:`.

    Correção 2026-10-17. O contrato de `historico` é "as mensagens cruas", e o
    cliente que faz o natural — guardar o que enviou — reenvia, a cada turno, o
    `Contexto:<~4.000 chars>\n\nPergunta: q` de **todos** os turnos anteriores.
    Medido, com texto real:

        turno     histórico = só a pergunta     histórico = mensagem crua
          1               1.178 tokens                 1.178 tokens
          3               1.613 tokens                 3.228 tokens
        prefill             7,4 s                       14,9 s

    São dois problemas, e o segundo é pior que o primeiro:

    1. **Latência.** Cada turno anterior custa os seus ~1.100 tokens de
       contexto de novo, a 4,6 ms/token. O `max_num_tokens: 8192` do servidor
       é o que impede isso de estourar a janela — provavelmente foi por isso
       que ele subiu de 6144 (§54.2), sem que a causa fosse nomeada.

    2. **Auditabilidade.** O contexto do turno 1 traz `[Fonte 1..5]`; o do
       turno 3 traz `[Fonte 1..4]`. Com os dois blocos no prompt, um
       `[Fonte 3]` na resposta é ambíguo — e a API devolve `fontes` **só do
       turno atual**. O usuário clica e vê o documento errado. É exatamente o
       defeito de numeração que `context.build_context` documenta e evita
       dentro de um turno; ele reaparecia entre turnos.

    O que se preserva é o que o histórico existe para dar: as perguntas
    anteriores e as respostas anteriores — a linha da conversa, que é o que
    resolve "e para ele?", "qual o prazo disso?". O contexto recuperado de um
    turno anterior não serve para isso, e não é o contexto do turno atual.

    `rsplit` e não `split`: o contexto pode conter a marca, e a NOSSA está
    sempre no fim. Assim a pergunta, que é a cauda, nunca é cortada.
    """
    if MARCA_PERGUNTA in content:
        return content.rsplit(MARCA_PERGUNTA, 1)[1]
    return content


def _partes_midia(midia: dict | None) -> list[dict]:
    """Payload da API -> content parts OpenAI (só a mensagem nova).

    O histórico continua textual: imagem de turnos anteriores não é reenviada.
    Isso é deliberado — o contexto recuperado de cada turno não é o do turno
    atual, e uma imagem antiga só custaria prefill e confundiria a resposta.
    """
    if not midia:
        return []
    partes: list[dict] = []
    for img in midia.get("imagens") or []:
        partes.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:{img['media_type']};base64,{img['dados']}",
            },
        })
    return partes


# Instrução adicional SÓ quando há imagem. Sem ela o system prompt manda
# responder "EXCLUSIVAMENTE no contexto" e o modelo ignora a imagem (medido:
# com contexto de 4.810 chars ele devolveu "Não encontrou."). A regra mantém
# o contrato epistêmico: o dado da imagem é identificado como tal e não vira
# [Fonte N]; números que só existem nela continuam sujeitos ao guard.
REGRA_MIDIA = """
- Se houver uma imagem anexada pelo usuário, ela é parte da pergunta e PODE
  ser usada para responder mesmo que o conteúdo não esteja no contexto. Ao
  usar um dado da imagem, diga que ele veio da imagem; não a cite como
  [Fonte N].
"""


_RE_FONTE_SNAPSHOT = re.compile(r"(?:^|\n)Fonte:\s+[^\n]+\(snapshot\b")


def _eh_turno_analitico(mensagem: dict[str, Any]) -> bool:
    if mensagem.get("selo") == "DADO_PARCIAL" or mensagem.get("rota") == "CONSULTAR":
        return True
    conteudo = mensagem.get("content") or ""
    if "Restrições fixas do provedor:" in conteudo and "Parâmetros desta consulta:" in conteudo:
        return True
    if "Vigilância Epidemiológica ·" in conteudo:
        return True
    return bool(_RE_FONTE_SNAPSHOT.search(conteudo))


def _higienizar_historico_documental(historico: list[dict] | None) -> list[dict]:
    """Remove conteúdo analítico estruturado de mensagens anteriores do assistente.

    Substitui tabelas e cartões telegráficos por um marcador neutro
    "[Consulta analítica sobre dados locais]", preservando as perguntas
    do usuário e a integridade de alternância user/assistant.
    Evita in-context style mimicry em modelos compactos.
    """
    if not historico:
        return []
    novo_hist = []
    for m in historico:
        if m.get("role") == "assistant" and _eh_turno_analitico(m):
            novo_hist.append({"role": "assistant", "content": "[Consulta analítica sobre dados locais]"})
            continue
        novo_hist.append(dict(m))
    return novo_hist


def montar_mensagens(pergunta: str, contexto: str, historico,
                     instrucoes: str, n_historico: int = 6,
                     limite_prompt_tokens: int | None = LIMITE_PROMPT_TOKENS,
                     midia: dict | None = None,
                     modo: str = "documental",
                     chars_por_token: float = CHARS_POR_TOKEN,
                     ) -> list[dict]:
    """Instruções + histórico recente + a pergunta com o contexto.

    O histórico é cortado em `n_historico` mensagens, e as mensagens de usuário
    passam por `_sem_contexto_recuperado` — ver o docstring de lá para a
    medição que motivou isso (a mensagem crua reenviava o contexto de cada
    turno anterior: 3.228 tokens de prompt no turno 3 contra 1.613).

    Cada turno recupera o **próprio** contexto, então o do turno anterior não é
    informação: é custo de prefill e ambiguidade de citação `[Fonte N]`.

    Depois disso o histórico ainda pode passar da janela do servidor — 6
    mensagens de até 8.000 chars (api.Mensagem) não têm teto por tokens —, e
    prompt acima de `max_num_tokens` é HTTP 500, não truncamento. Por isso há
    o segundo corte: `_cortar_historico` descarta os turnos mais antigos até a
    estimativa caber em `limite_prompt_tokens`. `None` desliga (experimentos
    que precisam medir o prompt cru).
    """
    partes = _partes_midia(midia)
    msgs: list[dict] = [{"role": "system",
                         "content": instrucoes + (REGRA_MIDIA if partes else "")}]
    hist_efetivo = (
        _higienizar_historico_documental(historico)
        if modo == "documental"
        else (historico or [])
    )
    for m in hist_efetivo[-n_historico:]:
        conteudo = m["content"]
        if m.get("role") == "user":
            conteudo = _sem_contexto_recuperado(conteudo)
        msgs.append({"role": m["role"], "content": conteudo})
    conteudo = (
        f"Contexto:\n{contexto}\n\nPergunta: {pergunta}"
        if contexto
        else f"Pergunta: {pergunta}"
    )
    if partes:
        # A imagem é dado do usuário, não trecho recuperado: o guard e as
        # fontes continuam cobrindo só o contexto dos guias. O aviso evita
        # que o modelo trate a imagem como documento citável.
        conteudo += ("\n\n(Imagem anexada pelo usuário; use-a como dado "
                     "complementar. Ela não é fonte documental do RAG.)")
        msgs.append({"role": "user", "content": [
            {"type": "text", "text": conteudo}, *partes]})
    else:
        msgs.append({"role": "user", "content": conteudo})
    if limite_prompt_tokens is not None:
        cortadas = _cortar_historico(msgs, limite_prompt_tokens, chars_por_token=chars_por_token)
        if cortadas:
            log.warning(
                "histórico cortado: %d mensagem(ns) descartada(s) para o "
                "prompt caber em %d tokens (estimativa %d, janela do servidor "
                "%d) — ver llm_client.LIMITE_PROMPT_TOKENS",
                cortadas, limite_prompt_tokens,
                tokens_do_prompt(msgs, chars_por_token=chars_por_token),
                JANELA_SERVIDOR_TOKENS)
    return msgs
