"""
PIPELINE DE RAG
===============
Recupera → monta contexto → chama o LLM → roda o guard de citação.

Este módulo é a razão de o EpidemAI ser um serviço e não uma biblioteca.
A lógica vivia no SRAGBack (`RagService`), o que obrigava o backend a
importar torch e sentence-transformers para responder uma pergunta. Como
serviço, o backend só faz HTTP e não sabe que existe vetor.

Contrato de resposta (inalterado — o frontend e o SRAGFront já dependem
dele, por isso a forma NÃO muda ao virar serviço):

    {
      "resposta": str,
      "selo": "DOCUMENTAL" | "SEM_RESPOSTA",
      "fontes": [{"n": int, "citacao": str, "pagina": int | None,
                   "trecho": str}],
      "guard": {"aprovado": bool, "numeros_sem_lastro": [...], "aviso": str},
      "recuperacao": {"n_hits": int, "chunks": [...]}
    }
"""
from __future__ import annotations

import logging
import re
import threading
import time

from .config import Settings, settings
from . import telemetria
from .context import (
    INSTRUCOES,
    INSTRUCOES_ANCORA,
    SEM_RESPOSTA,
    build_context,
    sanitizar_saida_latex,
)
from .guard import CitationGuard
from .llm_client import LlmClient, LlmIndisponivel, montar_mensagens
from .recusa import eh_recusa
from .retrieval import RetrievalTrace, Retriever, consulta_ancora
from .roteador import (
    _normalizar_texto,
    _OUTROS_AGRAVOS,
    _PADROES_CONCEITUAIS,
    _TERMOS_SRAG,
)
from .estado_conversacional import extrair_topico_ativo

log = logging.getLogger(__name__)


# ---------- gated retrieval: ancoragem determinística ----------
# Follow-up ("E quando coletar?") não tem âncora lexical: o BM25 e o denso
# não veem "SRAG" em lugar nenhum e a busca cai em leptospirose/rubéola.
# A correção não chama o LLM (custa 4-9 s em CPU): injeta o tópico ativo
# do estado conversacional na string de busca. A pergunta do usuário
# permanece intacta no prompt e no payload HTTP.

_AGRAVOS_SRAG_NUCLEO = _TERMOS_SRAG - {
    "gestante", "gestantes", "oseltamivir", "tamiflu", "respiratorio"
}


def _eh_pergunta_dependente(pergunta: str, historico: list[dict] | None) -> bool:
    """True se a pergunta é elíptica/dependente de contexto conversacional.

    Retorna False imediatamente sem histórico (a primeira mensagem é
    autônoma), para perguntas conceituais/metodológicas (não se ancoram
    num agravo) e quando a própria pergunta já nomeia um agravo.
    Qualquer pergunta clínica/epidemiológica em diálogo subsequente que
    não nomeie explicitamente um agravo herda o tópico ativo da conversa.
    """
    if not historico:
        return False

    t = _normalizar_texto(pergunta)

    if any(re.search(p, t) for p in _PADROES_CONCEITUAIS):
        return False

    if (any(re.search(rf"\b{re.escape(k)}\b", t) for k in _OUTROS_AGRAVOS)
            or any(re.search(rf"\b{re.escape(x)}\b", t) for x in _AGRAVOS_SRAG_NUCLEO)):
        return False

    return True


_TERMOS_MANIFESTACAO_CLINICA = re.compile(
    r"\b(sintomas?|sinais?|manifestac\w*|quadro clinico|faixas? etarias?|criancas?|bebes?|lactentes?|idosos?|gravidade|alerta|complicac\w*)\b"
)


def _ancorar_pergunta(pergunta: str, historico: list[dict] | None) -> str:
    """Query para o motor híbrido; anexa o tópico ativo se a pergunta depende dele.

    Para perguntas sobre manifestações clínicas sob SRAG, expande com o vocabulário
    normativo de gravidade e complicações hospitalares do Ministério da Saúde,
    evitando que a busca plana favoreça chunks de resfriado/SG comum.
    """
    if _eh_pergunta_dependente(pergunta, historico):
        topico = extrair_topico_ativo(historico)
        t = _normalizar_texto(pergunta)
        if topico == "SRAG" and _TERMOS_MANIFESTACAO_CLINICA.search(t):
            return f"{pergunta} SRAG influenza sinais de agravamento alerta complicacoes"
        return f"{pergunta} {topico}"
    return pergunta



# ---------- montadores de payload (única fonte de cada forma) ----------
def _fontes(blocos) -> list[dict]:
    """`[{n, citacao, pagina, trecho}]` pela POSIÇÃO no contexto (1-based,
    sem buracos) — é a mesma lista em `/perguntar`, `/perguntar-stream` e
    `/buscar`, e divergência aqui é o que rotula a fonte errada no frontend
    (§51.1). `pagina`/`trecho` são aditivos: quem só conhece `n`/`citacao`
    continua funcionando."""
    return [{"n": i + 1, "citacao": b.citacao,
             "pagina": b.pagina, "trecho": b.trecho}
            for i, b in enumerate(blocos)]


def _payload_sem_resposta(hits) -> dict:
    """RN06: abaixo do limiar a resposta é "não encontrei", nunca uma resposta
    do modelo sem lastro no corpus. `n_hits` é len(hits), coerente com o ramo
    DOCUMENTAL abaixo — antes era 0 fixo, o que contradizia `chunks` vir
    preenchido (hits existem, só nenhum passou do limiar de contexto)."""
    return {
        "resposta": SEM_RESPOSTA,
        "selo": "SEM_RESPOSTA",
        "fontes": [],
        "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
        "recuperacao": {"n_hits": len(hits),
                        "chunks": [h.como_dict() for h in hits]},
    }


def _payload_documental(resposta: str, blocos, guard, hits) -> dict:
    """Contrato de resposta de `/perguntar` e do evento `fim` do stream —
    a forma que SRAGFront consome e que NÃO pode mudar."""
    return {
        "resposta": resposta,
        "selo": "DOCUMENTAL",
        "fontes": _fontes(blocos),
        "guard": guard.como_dict(),
        "recuperacao": {"n_hits": len(hits),
                        "chunks": [h.como_dict() for h in hits]},
    }


class RagPipeline:
    """Estado vivo do serviço: um Retriever, um cliente de LLM, um lock.

    O lock não é decorativo. O Retriever segura uma conexão sqlite3 e um
    numpy de embeddings; o sqlite3 é thread-affine e o numpy não é
    thread-safe para escrita. Sem o lock, duas requisições simultâneas
    corrompem a leitura.
    """

    def __init__(self, cfg: Settings | None = None, carregar_modelo: bool = False):
        self.cfg = cfg or settings
        self.indice_ok = False
        self.erro_indice: str | None = None
        self.llm = LlmClient(self.cfg)
        self._lock = threading.Lock()
        self._retriever: Retriever | None = None
        try:
            # sem modelo no start: o /health não deve pagar ~30 s de carga.
            # Os embeddings entram no primeiro /perguntar.
            self._retriever = Retriever(self.cfg, carregar_modelo=carregar_modelo)
            self.indice_ok = True
        except Exception as e:  # noqa: BLE001 - índice ausente não derruba o serviço
            self.erro_indice = str(e)
            log.warning("índice RAG indisponível: %s", e)

    # ---------- status ----------
    def llm_disponivel(self) -> bool:
        return self.llm.disponivel()

    def status(self) -> dict:
        """Mesma forma que o SRAGFront consome via /api/chat/status."""
        status = {
            "llm_disponivel": self.llm_disponivel(),
            "indice_carregado": self.indice_ok,
            "embedding_model": self.cfg.embedding_model,
            "cross_encoder_model": self.cfg.cross_encoder_model,
            "rerank": self.cfg.rerank_enabled,
            "fusao": self.cfg.fusao,
        }
        if self._retriever is not None:
            status["reranker"] = self._retriever.reranker_status()
            identidade = getattr(self._retriever, "index_identity", None)
            if identidade is not None:
                from dataclasses import asdict
                status["index_identity"] = asdict(identidade)
        return status

    def _identificar_topico_busca(self, pergunta: str, historico: list[dict] | None) -> str | None:
        t = _normalizar_texto(pergunta)
        for chave in _OUTROS_AGRAVOS:
            if re.search(rf"\b{re.escape(chave)}\b", t):
                return chave.title()
        for chave in _AGRAVOS_SRAG_NUCLEO:
            if re.search(rf"\b{re.escape(chave)}\b", t):
                return "SRAG"
        if historico:
            return extrair_topico_ativo(historico)
        return None

    # ---------- recuperação ----------
    def recuperar(self, pergunta: str, historico: list[dict] | None = None,
                  trace: RetrievalTrace | None = None,
                  timeout: float | None = None):
        if self._retriever is None:
            raise RuntimeError(self.erro_indice or "índice RAG indisponível")
        adquirido = self._lock.acquire(timeout=timeout if timeout is not None else -1)
        if not adquirido:
            raise TimeoutError("tempo limite para acesso à recuperação RAG excedido")
        t_rec_0 = time.perf_counter()
        try:
            if self._retriever._V is None:
                self._retriever.carregar_embeddings()
            topico = self._identificar_topico_busca(pergunta, historico)
            hits = self._retriever.buscar(
                _ancorar_pergunta(pergunta, historico), topico=topico,
                trace=trace)
            telemetria.registrar_span_otel("rag.recuperar", {
                "latencia_ms": round((time.perf_counter() - t_rec_0) * 1000, 3),
                "hits": len(hits),
            })
            return hits
        finally:
            self._lock.release()

    def _empacotar(self, pergunta: str, hits,
                   trace: RetrievalTrace | None = None):
        """Contexto do caminho normal é por score; com âncora, por custo.

        A âncora lexical é um chunk pequeno e exato que o reranker pode
        rebaixar. O empacotamento por custo (§63.2) o mantém no orçamento e
        descarta o chunk grande que não cabe — sem essa troca, a âncora era
        inserida no fim e o `pula` a descartava por falta de espaço.
        """
        ordem = ("custo" if (self.cfg.expansao_consultas
                             and consulta_ancora(pergunta))
                 else "score")
        contexto, blocos = build_context(hits, ordem=ordem)
        if trace is not None:
            trace.contexto = [b.chunk_id for b in blocos]
        return contexto, blocos

    def _instrucoes(self, pergunta: str) -> str:
        """Instruções do prompt; a restrição extra só existe com âncora.

        O prompt global é parte do caminho textual congelado: mudá-lo alterou
        26/29 respostas do holdout em 2026-10-22. A restrição anti-extrapolação
        fica restrita às perguntas que usam um conceito fora do vocabulário do
        corpus, que é exatamente onde o modelo inventou justificativa na Q2.
        """
        if self.cfg.expansao_consultas and consulta_ancora(pergunta):
            return INSTRUCOES + INSTRUCOES_ANCORA
        return INSTRUCOES

    def warmup(self) -> dict:
        """Carrega o que hoje só entra no primeiro request (§62.28).

        Medido no log de metadados: o primeiro POST paga **23,2 s** de carga
        (embedding bekko + cross-encoder pt-v2) e mais ~4 s de kernel frio do
        motor — o serviço sobe em 4 s e o primeiro usuário paga a diferença.
        Aqui a diferença é paga no boot, uma vez, por deploy.

        Idempotente e nunca fatally: LLM fora do ar só vira `llm_erro`, porque
        um warmup que derruba o boot seria pior que o frio que ele evita. O
        guard de retorno é o **mesmo** request: nenhum texto muda, nenhum
        prompt muda — o que muda é QUANDO o peso é carregado.

        Devolve a fase e o tempo de cada uma (vai para o log de boot).
        """
        marcas: dict = {}
        if self._retriever is None:
            return {"erro": self.erro_indice or "índice RAG indisponível"}
        t0 = time.perf_counter()
        with self._lock:
            if self._retriever._V is None:
                self._retriever.carregar_embeddings()
            marcas["embeddings_s"] = round(time.perf_counter() - t0, 2)
        if self.cfg.rerank_enabled:
            t0 = time.perf_counter()
            try:
                self._retriever.warmup_reranker()
            except Exception as e:  # noqa: BLE001 - warmup não derruba o boot
                marcas["reranker_erro"] = str(e)[:120]
            marcas["reranker_s"] = round(time.perf_counter() - t0, 2)
        t0 = time.perf_counter()
        try:
            # 1 token basta para aquecer prefill + primeiro passo de decode;
            # gerar mais só alonga o boot. É a mesma rota do cliente real.
            self.llm.chat([{"role": "user", "content": "ok"}], max_tokens=1)
            marcas["llm_s"] = round(time.perf_counter() - t0, 2)
        except Exception as e:  # noqa: BLE001 - LLM pode estar fora do ar
            marcas["llm_erro"] = str(e)[:120]
        t0 = time.perf_counter()
        try:
            from epidemai.semantica import obter_classificador_semantico

            obter_classificador_semantico()
            marcas["semantica_s"] = round(time.perf_counter() - t0, 2)
        except Exception as e:  # noqa: BLE001 - warmup não derruba o boot
            marcas["semantica_erro"] = str(e)[:120]
        marcas["total_s"] = round(
            sum(v for k, v in marcas.items() if k.endswith("_s")), 2)
        return marcas

    def _recuperar_seguro(self, pergunta: str, historico: list[dict] | None = None):
        """Chama self.recuperar tolerando mocks/duplos de teste que aceitam só (pergunta)."""
        try:
            return self.recuperar(pergunta, historico)
        except TypeError as e:
            if "positional argument" in str(e) or "unexpected keyword" in str(e):
                return self.recuperar(pergunta)
            raise

    def buscar(self, pergunta: str, historico: list[dict] | None = None) -> dict:
        """Recuperação pura, sem LLM. Para depurar o ranking isoladamente."""
        ancorada = _ancorar_pergunta(pergunta, historico)
        hits = self._recuperar_seguro(pergunta, historico)
        contexto, blocos = self._empacotar(pergunta, hits)
        return {
            "pergunta": pergunta,
            "pergunta_ancorada": ancorada,
            "contexto": contexto,
            "n_hits": len(hits),
            "blocos": _fontes(blocos),
            "chunks": [h.como_dict() for h in hits],
        }

    # ---------- pipeline completo ----------
    def responder_stream(self, pergunta: str, historico=None, midia=None):
        """Itera a resposta token a token e emite os eventos no fim.

        O ganho é de **latência percebida** (§54.1), e o que ele vale no
        caminho real foi remedido em 2026-10-17 (3 perguntas, stream e
        não-stream na mesma pergunta, `taskset -c 0,2,4,6`, LLM no ar):

            recuperação (índice + rerank + empacotamento)   1,2 s
            prefill até o 1º token                          3,9-5,8 s
            --------------------------------------------------------
            1º token, medido do POST                        5,1-7,0 s
            total do stream                                 8,5-12,1 s
            total do não-stream                             8,6-12,2 s
            --------------------------------------------------------
            **ganho percebido = total - 1º token             3,4-5,2 s**

        Três controles que fazem esses números valerem:

        1. **O stream é de graça.** Total do stream e do não-stream batem
           dentro de 0,4 s (10,71/11,09; 8,54/8,59; 12,13/12,15) — ligar o
           streaming não custa throughput.
        2. **O texto não muda.** 620/620, 618/618 e 809/809 chars, nas três.
        3. **O tamanho da resposta é controlado**, porque é ele que faz a
           variância: 131 chars / 39 tokens dão 8,5 s; 872 chars / 253 tokens
           dão 13,9 s (data/sweep/latencia_e2e.json).

        **Correção 2026-10-17 do número que estava aqui.** O docstring dizia
        "primeiro token chega ~1,0 s". O número vem do §54.1, que é real, mas
        foi medido com um prompt **sem contexto**: o experimento mandava
        `f"Pergunta: {pergunta}\n\nResponda em 2 frases."`, sem as instruções de
        sistema e sem os ~1.000 tokens recuperados. Prefill de 30 tokens dá
        1,1 s; prefill de 1.000 tokens dá a tabela acima. O ganho percebido
        real é ~4 s, não ~9 s — o feature continua valendo, mas por outro
        valor. (O cabeçalho de `llm_client.chat_stream` já dizia "prefill 2,7 s
        + primeiro token 6,0 s", bem mais perto do caminho de produção. Os
        dois docstrings divergiam, e o errado era este.)

        Não há truque de relógio aqui — o trabalho de recuperação e de prefill
        acontece ANTES do primeiro evento, então o evento `inicio` mede só
        isso, e (1º `delta` - `inicio`) dá o prefill de verdade.

        Protocolo (SSE, um `data:` por evento):

            {"tipo": "inicio", "n_hits": N, "fontes": [...], "contexto_chars": C}
            {"tipo": "delta", "texto": "..."}        # repetido
            {"tipo": "fim", "selo": ..., "guard": {...}, "resposta": "..."}

        Medido hoje: 41 a 61 `delta` para 618 a 809 chars de resposta, ou seja
        ~12 chars (~3-4 tokens) por evento. **O `delta` não é um token** —
        quem contar tokens por evento chega a ~1/4 do valor real.

        Por que o `guard` vem no `fim` e não no meio: o `CitationGuard`
        verifica a resposta INTEIRA, então reprovar exigiria reescrever texto
        já entregue ao usuário — o que §49 registrou como proibido (o guard
        marca, não corrige). Emitir os números sem lastro antes do veredito é
        coerente com essa regra: o selo chega logo atrás do último token, e o
        frontend decide o que exibir.

        Retorna também a lista de fontes e o selo, para o chamador montar o
        cabeçalho HTTP antes de o corpo começar -- é o que permite mostrar as
        fontes enquanto o modelo ainda está escrevendo.
        """
        hits = self._recuperar_seguro(pergunta, historico)
        contexto, blocos = self._empacotar(pergunta, hits)
        fontes = _fontes(blocos)

        if not blocos:
            # RN06 — ver `_payload_sem_resposta`.
            yield {"tipo": "inicio", "n_hits": len(hits), "fontes": [],
                   "contexto_chars": 0}
            yield {"tipo": "fim", "resposta": SEM_RESPOSTA, "selo": "SEM_RESPOSTA",
                   "guard": {"aprovado": True, "numeros_sem_lastro": [], "aviso": ""},
                   "fontes": [],
                   "recuperacao": {"n_hits": len(hits),
                                   "chunks": [h.como_dict() for h in hits]}}
            return

        topico = self._identificar_topico_busca(pergunta, historico)
        pergunta_prompt = (
            f"[Tópico em foco: {topico}] {pergunta}"
            if topico and _eh_pergunta_dependente(pergunta, historico)
            else pergunta
        )
        mensagens = montar_mensagens(pergunta_prompt, contexto, historico,
                                     self._instrucoes(pergunta),
                                     midia=midia,
                                     modo="documental")
        yield {"tipo": "inicio", "n_hits": len(hits), "fontes": _fontes(blocos),
               "contexto_chars": len(contexto)}

        # guard provisório: o mesmo regex sobre o texto já entregue, para o
        # frontend poder marcar enquanto escreve. Não reprova (um `9` pode
        # virar `9,5%` nos próximos tokens); o veredito definitivo é o do
        # `fim`.
        parcial, sem_lastro_vistos = "", set()
        guard_parcial = CitationGuard(contexto)      # o contexto não muda
        try:
            for pedaco in self.llm.chat_stream(mensagens):
                parcial += pedaco
                yield {"tipo": "delta", "texto": pedaco}
                novos = set(guard_parcial
                            .verificar_parcial(parcial).numeros_sem_lastro)
                if novos - sem_lastro_vistos:
                    sem_lastro_vistos |= novos
                    yield {"tipo": "aviso_guard", "provisorio": True,
                           "numeros_sem_lastro": sorted(sem_lastro_vistos),
                           "aviso": ("número sem lastro no contexto até aqui; "
                                     "pode completar nos próximos tokens")}
        except LlmIndisponivel as e:
            log.warning("stream interrompido: %s", e)
            if not parcial:
                yield {"tipo": "fim", "resposta": SEM_RESPOSTA,
                       "selo": "SEM_RESPOSTA", "fontes": fontes,
                       "guard": {"aprovado": False,
                                 "numeros_sem_lastro": [],
                                 "aviso": f"LLM indisponível: {e}"}}
                return
            # resposta parcial: entrega o que tem, marcada como incompleta
            yield {"tipo": "fim", "resposta": parcial, "selo": "PARCIAL",
                   "fontes": fontes,
                   "guard": CitationGuard(contexto).verificar(parcial).como_dict()}
            return

        resposta = sanitizar_saida_latex(parcial)
        # Recusa do modelo não é resposta documental. O detector roda só no
        # fim porque o `fim` substitui o texto acumulado no frontend; trocar
        # antes exigiria reescrever um stream já entregue.
        if eh_recusa(resposta):
            log.info("stream: recusa convertida em SEM_RESPOSTA")
            yield {"tipo": "fim", **_payload_sem_resposta(hits)}
            return
        guard = CitationGuard(contexto).verificar(resposta)
        if not guard.aprovado:
            log.warning("stream: guard reprovou: %s", guard.numeros_sem_lastro)
        yield {"tipo": "fim", **_payload_documental(resposta, blocos, guard, hits)}

    def responder(self, pergunta: str, historico=None, midia=None) -> dict:
        hits = self._recuperar_seguro(pergunta, historico)
        contexto, blocos = self._empacotar(pergunta, hits)

        if not blocos:
            # RN06 — ver `_payload_sem_resposta`.
            return _payload_sem_resposta(hits)

        topico = self._identificar_topico_busca(pergunta, historico)
        pergunta_prompt = (
            f"[Tópico em foco: {topico}] {pergunta}"
            if topico and _eh_pergunta_dependente(pergunta, historico)
            else pergunta
        )
        mensagens = montar_mensagens(pergunta_prompt, contexto, historico,
                                     self._instrucoes(pergunta),
                                     midia=midia,
                                     modo="documental")
        resposta = sanitizar_saida_latex(self.llm.chat(mensagens))
        if eh_recusa(resposta):
            log.info("recusa convertida em SEM_RESPOSTA")
            return _payload_sem_resposta(hits)
        guard = CitationGuard(contexto).verificar(resposta)

        if not guard.aprovado:
            # o guard NÃO reescreve a resposta: marca e deixa o usuário ver
            log.warning("guard reprovou: %s", guard.numeros_sem_lastro)

        return _payload_documental(resposta, blocos, guard, hits)


_pipeline: RagPipeline | None = None
_lock_pipeline = threading.Lock()


def pipeline() -> RagPipeline:
    """Instância única do processo — o Retriever não é recriável por request."""
    global _pipeline
    if _pipeline is None:
        with _lock_pipeline:
            if _pipeline is None:
                _pipeline = RagPipeline()
    return _pipeline
