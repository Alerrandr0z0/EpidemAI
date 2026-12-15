"""Sintetizador documental sem LLM (QFMDS + Colibri sentence-scoring + MMR + Realizador Discursivo).

Implementa ``ClienteLLMProtocol`` como substituto drop-in do ``LlmClient`` para
ambientes com CPU/RAM limitados, reutilizando o ``OpenVinoEmbedder`` já carregado
pelo ``Retriever`` (zero RAM extra e zero alucinação numérica).
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
import logging
import re
import unicodedata
from typing import Any

import numpy as np

from epidemai.core.config import Settings, settings
from epidemai.rag.contratos import ClienteLLMProtocol
from .contexto import SEM_RESPOSTA
from .llm_client import LlmIndisponivel

log = logging.getLogger(__name__)

_MARCA_CONTEXTO = "Contexto:\n"
_MARCA_PERGUNTA = "\n\nPergunta: "
_RE_BLOCO_FONTE = re.compile(r"(?m)^\[Fonte\s+(\d+)\]\s*(.*)$")
_RE_LISTA_ITEM = re.compile(r"^\s*(?:[-•*]|\d+[.)]|[a-z]\))\s+(.+)$")
_RE_SENTENCA = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9\-•(])")
_RE_ABREVIACAO = re.compile(r"\b(?:dr|dra|sr|sra|prof|profa|etc|ex|pág|pag|nº|fig|vol|obs|cap)\.$", re.I)
_RE_TOKEN = re.compile(r"[a-z0-9]{2,}")
_RE_IMAGEM_NOTA = re.compile(r"\n\n\(Imagem anexada pelo usuário;.*?\)$", re.S)

_STOPWORDS = frozenset({
    "a", "ao", "aos", "as", "com", "como", "da", "das", "de", "do", "dos", "e",
    "em", "entre", "era", "essa", "esse", "esta", "este", "foi", "ha", "mais",
    "mas", "na", "nas", "no", "nos", "o", "os", "ou", "para", "pela", "pelas",
    "pelo", "pelos", "por", "qual", "quais", "quando", "que", "se", "sem",
    "ser", "seu", "sua", "sao", "sobre", "tem", "um", "uma", "uns", "umas",
})

_RE_INT_NUMERICA = re.compile(
    r"\b(?:prazo|quant[oa]s?|dias?|horas?|meses?|anos?|idade|dose|dosagem|temperatura|quando|periodo|duracao|intervalo)\b"
)
_RE_INT_LISTA = re.compile(
    r"\b(?:quais|sinais|sintomas|criterios|grupos|indicacoes|fatores|exames|medidas|condutas|tratamento|manejo)\b"
)
_RE_INT_DEFINICAO = re.compile(
    r"\b(?:o que e|definicao|define|caracteriza|conceito|significa)\b"
)
_RE_TEM_TEMPO_OU_NUM = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:h|hs|hora|horas|dia|dias|semana|semanas|mes|meses|ano|anos|mg|ml|kg|%|°c)?\b",
    re.I,
)
_RE_DEFINIDOR = re.compile(
    r"\b(?:define-se|caracterizad[oa]|individuo com|paciente com|caso suspeito|caso confirmado|e uma?|consiste em)\b"
)
_RE_SO_REFERENCIA_QUADRO = re.compile(
    r"\b(?:destacad[oa]\s+no\s+quadro|apresentad[oa]s?\s+no\s+quadro|ver\s+quadro|conforme\s+quadro|na\s+tabela\s+\d+|no\s+quadro\s+\d+)\b"
)
_AGRAVOS_COMUNS = frozenset({
    "dengue", "chikungunya", "zika", "influenza", "covid", "srag", "leptospirose",
    "tuberculose", "malaria", "sarampo", "rubeola", "meningite", "febre amarela",
    "hepatite", "raiva", "peste", "escorpionismo", "ofidico", "chagas", "hanseniase",
    "sifilis", "mpox", "oropouche", "botulismo", "tetano", "coqueluche", "difteria",
})


@dataclass(frozen=True)
class _Unidade:
    fonte_n: int
    cabecalho: str
    texto: str
    tipo: str  # "prosa" | "item" | "tabela"
    pos_bloco: int
    pos_unidade: int


def _normalizar_ascii(texto: str) -> str:
    sem = "".join(
        c for c in unicodedata.normalize("NFKD", texto.lower()) if not unicodedata.combining(c)
    )
    return re.sub(r"\s+", " ", sem).strip()


def _tokens_conteudo(texto: str) -> set[str]:
    return {t for t in _RE_TOKEN.findall(_normalizar_ascii(texto)) if t not in _STOPWORDS}


def _eh_ruido_ou_cabecalho_solto(texto: str) -> bool:
    t = texto.strip()
    if len(t) < 24:
        return True
    if t.endswith(":"):
        return True
    t_norm = _normalizar_ascii(t)
    if len(t) < 120 and _RE_SO_REFERENCIA_QUADRO.search(t_norm):
        return True
    # Títulos curtos sem verbo nem pontuação final (ex.: "Categorias de risco clínico e indicações...")
    if len(t) < 110 and not re.search(r"[.!?]", t) and not _RE_TEM_TEMPO_OU_NUM.search(t):
        if not re.search(
            r"\b(?:deve|devem|pode|podem|e|sao|foi|ocorre|ocorrem|realizada|considerado|caracterizado|solicitar|notificado)\b",
            t_norm,
        ):
            return True
    return False
def _limpar_texto_unidade(texto: str) -> str:
    txt = re.sub(r"::\s*", ": ", texto)
    txt = re.sub(r"\s+", " ", txt).strip()
    txt = re.sub(r"^[-•*]\s+", "", txt).strip()
    return txt


def _extrair_texto_mensagem(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        partes = [str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text"]
        return "\n".join(partes)
    return str(content or "")


def _extrair_contexto_e_pergunta(mensagens: list[dict[str, Any]]) -> tuple[str, str]:
    for msg in reversed(mensagens):
        if msg.get("role") != "user":
            continue
        bruto = _extrair_texto_mensagem(msg.get("content", ""))
        bruto = _RE_IMAGEM_NOTA.sub("", bruto).strip()
        if _MARCA_PERGUNTA in bruto:
            antes, pergunta = bruto.rsplit(_MARCA_PERGUNTA, 1)
            contexto = antes[len(_MARCA_CONTEXTO) :] if antes.startswith(_MARCA_CONTEXTO) else antes
            return contexto.strip(), pergunta.strip()
        return "", bruto.strip()
    return "", ""


def _parsear_blocos(contexto: str) -> list[tuple[int, str, str]]:
    if not contexto:
        return []
    partes = re.split(r"\n\s*---\s*\n", contexto)
    blocos: list[tuple[int, str, str]] = []
    for parte in partes:
        parte = parte.strip()
        if not parte:
            continue
        linhas = parte.splitlines()
        m = _RE_BLOCO_FONTE.match(linhas[0].strip())
        if not m:
            continue
        fonte_n = int(m.group(1))
        cabecalho = m.group(2).strip()
        corpo = "\n".join(linhas[1:]).strip()
        if corpo:
            blocos.append((fonte_n, cabecalho, corpo))
    return blocos


def _dividir_sentencas(paragrafo: str) -> list[str]:
    brutas = [s.strip() for s in _RE_SENTENCA.split(paragrafo) if s.strip()]
    if len(brutas) <= 1:
        return brutas
    fundidas: list[str] = [brutas[0]]
    for s in brutas[1:]:
        if _RE_ABREVIACAO.search(fundidas[-1]):
            fundidas[-1] = f"{fundidas[-1]} {s}"
        else:
            fundidas.append(s)
    return fundidas


def _segmentar_unidades(blocos: list[tuple[int, str, str]]) -> list[_Unidade]:
    unidades: list[_Unidade] = []
    for pos_bloco, (fonte_n, cabecalho, corpo) in enumerate(blocos):
        pos_u = 0
        linhas = corpo.splitlines()
        buf_prosa: list[str] = []

        def _descarregar_prosa() -> None:
            nonlocal pos_u
            if not buf_prosa:
                return
            paragrafo = " ".join(buf_prosa).strip()
            buf_prosa.clear()
            for sent in _dividir_sentencas(paragrafo):
                limpa = _limpar_texto_unidade(sent)
                if not _eh_ruido_ou_cabecalho_solto(limpa):
                    unidades.append(_Unidade(fonte_n, cabecalho, limpa, "prosa", pos_bloco, pos_u))
                    pos_u += 1

        for linha in linhas:
            raw = linha.strip()
            if not raw:
                _descarregar_prosa()
                continue
            if raw.startswith("|") and raw.endswith("|"):
                _descarregar_prosa()
                if set(raw.replace("|", "").replace("-", "").replace(":", "").strip()) == set():
                    continue
                limpa = _limpar_texto_unidade(raw)
                if len(limpa) >= 16:
                    unidades.append(_Unidade(fonte_n, cabecalho, limpa, "tabela", pos_bloco, pos_u))
                    pos_u += 1
                continue
            m_item = _RE_LISTA_ITEM.match(raw)
            if m_item:
                _descarregar_prosa()
                limpa = _limpar_texto_unidade(m_item.group(1))
                if len(limpa) >= 16:
                    unidades.append(_Unidade(fonte_n, cabecalho, limpa, "item", pos_bloco, pos_u))
                    pos_u += 1
                continue
            buf_prosa.append(raw)
        _descarregar_prosa()
    return unidades


def _jaccard_tokens(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class SintetizadorQFMDS:
    """Sintetizador Query-Focused Multi-Document Summarization sem LLM."""

    def __init__(
        self,
        cfg: Settings | None = None,
        *,
        obter_modelo_embedding: Callable[[], Any] | None = None,
        max_unidades: int = 5,
        orcamento_resposta_chars: int = 950,
        mmr_lambda: float = 0.72,
    ) -> None:
        self.cfg = cfg or settings
        self._obter_modelo_embedding = obter_modelo_embedding
        self._embedder_local: Any = None
        self._max_unidades = max(1, int(max_unidades))
        self._orcamento_resposta_chars = max(200, int(orcamento_resposta_chars))
        self._mmr_lambda = float(mmr_lambda)

    def disponivel(self, timeout: float = 5.0) -> bool:
        _ = timeout
        return True

    def _obter_embedder(self) -> Any:
        if self._obter_modelo_embedding is not None:
            try:
                emb = self._obter_modelo_embedding()
                if emb is not None:
                    return emb
            except Exception:  # noqa: BLE001
                log.warning("qfmds: embedder compartilhado indisponível", exc_info=True)
        if self._embedder_local is not None:
            return self._embedder_local
        ov_dir = getattr(self.cfg, "embedding_openvino_dir", None)
        if ov_dir is not None and ov_dir.is_dir() and (ov_dir / "tokenizer.json").is_file():
            try:
                from epidemai.core.openvino_embedder import OpenVinoEmbedder

                emb = OpenVinoEmbedder(
                    ov_dir,
                    max_length=getattr(self.cfg, "embed_max_length", 1024) or 768,
                    threads=getattr(self.cfg, "torch_threads", 4),
                    batch_size=getattr(self.cfg, "embed_batch", 8),
                )
                emb._localizar_xml()
                self._embedder_local = emb
                return self._embedder_local
            except Exception:  # noqa: BLE001
                log.warning("qfmds: OpenVinoEmbedder indisponível em %s", ov_dir, exc_info=True)
        return None

    def _pontuar_denso(
        self, pergunta: str, unidades: list[_Unidade]
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        embedder = self._obter_embedder()
        if embedder is None:
            return None, None
        textos = [u.texto for u in unidades]
        try:
            try:
                embs_u = np.asarray(
                    embedder.encode(textos, normalize_embeddings=True, prompt_name="document"),
                    dtype=np.float32,
                )
                emb_q = np.asarray(
                    embedder.encode([pergunta], normalize_embeddings=True, prompt_name="query")[0],
                    dtype=np.float32,
                )
            except TypeError:
                embs_u = np.asarray(
                    embedder.encode(textos, normalize_embeddings=True),
                    dtype=np.float32,
                )
                emb_q = np.asarray(
                    embedder.encode([pergunta], normalize_embeddings=True)[0],
                    dtype=np.float32,
                )
            sim_q = (embs_u @ emb_q).astype(np.float64)
            sim_uu = (embs_u @ embs_u.T).astype(np.float64)
            return sim_q, sim_uu
        except Exception:  # noqa: BLE001
            log.warning("qfmds: falha no scoring denso; usando fallback lexical", exc_info=True)
            return None, None

    def _selecionar_unidades(
        self, pergunta: str, unidades: list[_Unidade]
    ) -> list[tuple[_Unidade, float]]:
        if not unidades:
            return []
        q_norm = _normalizar_ascii(pergunta)
        q_toks = _tokens_conteudo(pergunta)
        u_toks = [_tokens_conteudo(u.texto) for u in unidades]

        pede_num = bool(_RE_INT_NUMERICA.search(q_norm))
        pede_lista = bool(_RE_INT_LISTA.search(q_norm))
        pede_def = bool(_RE_INT_DEFINICAO.search(q_norm))
        agravos_q = {ag for ag in _AGRAVOS_COMUNS if re.search(rf"\b{re.escape(ag)}\b", q_norm)}

        # Sinal lexical normalizado
        lex_raw = np.array(
            [
                (len(q_toks & ut) / max(len(q_toks), 1)) if q_toks else 0.0
                for ut in u_toks
            ],
            dtype=np.float64,
        )
        lex_max = float(lex_raw.max()) if lex_raw.size else 0.0
        lex_norm = lex_raw / lex_max if lex_max > 0 else lex_raw

        # Pré-seleção leve (máx. 8 candidatas) para evitar N batches densos em CPUs fracas:
        # mantém a primeira unidade de cada bloco + melhores por lexical/intenção.
        max_cand_denso = 8
        if len(unidades) > max_cand_denso:
            pre_scores = []
            for i, u in enumerate(unidades):
                u_norm = _normalizar_ascii(u.texto)
                prior_b = 1.0 / (1.0 + 0.15 * u.pos_bloco)
                b_pre = 0.0
                if u.pos_unidade == 0:
                    b_pre += 0.15
                if pede_num and _RE_TEM_TEMPO_OU_NUM.search(u.texto):
                    b_pre += 0.12
                if pede_lista and u.tipo == "item":
                    b_pre += 0.10
                if pede_def and _RE_DEFINIDOR.search(u_norm):
                    b_pre += 0.12
                if "[texto extraido da figura]" in u_norm:
                    b_pre -= 0.15
                if agravos_q:
                    agravos_u = {ag for ag in _AGRAVOS_COMUNS if re.search(rf"\b{re.escape(ag)}\b", u_norm)}
                    if agravos_u and not (agravos_u & agravos_q):
                        b_pre -= 0.30
                pre_scores.append((0.70 * float(lex_norm[i]) + 0.30 * prior_b + b_pre, -i, i))
            pre_scores.sort(reverse=True)
            keep_idx = sorted(i for _, _, i in pre_scores[:max_cand_denso])
            unidades = [unidades[i] for i in keep_idx]
            u_toks = [u_toks[i] for i in keep_idx]
            lex_norm = lex_norm[keep_idx]

        # Sinal denso (Colibri) em 1 único batch curto (<= 8 unidades)
        sim_q, sim_uu = self._pontuar_denso(pergunta, unidades)
        sim_q_max = float(sim_q.max()) if (sim_q is not None and sim_q.size) else None
        if sim_q is not None and sim_q.size:
            d_min, d_max = float(sim_q.min()), float(sim_q.max())
            d_norm = (sim_q - d_min) / max(d_max - d_min, 1e-9) if d_max > d_min else np.ones_like(sim_q)
        else:
            d_norm = None

        relevancias = np.zeros(len(unidades), dtype=np.float64)
        for i, u in enumerate(unidades):
            prior_bloco = 1.0 / (1.0 + 0.15 * u.pos_bloco)
            bonus = 0.0
            u_norm = _normalizar_ascii(u.texto)
            if pede_num and _RE_TEM_TEMPO_OU_NUM.search(u.texto):
                bonus += 0.12
            if pede_lista and u.tipo == "item":
                bonus += 0.10
            if pede_def and _RE_DEFINIDOR.search(u_norm):
                bonus += 0.12
            if "[texto extraido da figura]" in u_norm:
                bonus -= 0.15
            if agravos_q:
                agravos_u = {ag for ag in _AGRAVOS_COMUNS if re.search(rf"\b{re.escape(ag)}\b", u_norm)}
                if agravos_u and not (agravos_u & agravos_q):
                    bonus -= 0.30
            if d_norm is not None:
                relevancias[i] = 0.60 * d_norm[i] + 0.30 * lex_norm[i] + 0.10 * prior_bloco + bonus
            else:
                relevancias[i] = 0.80 * lex_norm[i] + 0.20 * prior_bloco + bonus

        # MMR iterativo com controle de redundância, corte de relevância e orçamento
        escolhidos: list[int] = []
        usados_chars = 0
        candidatos = list(range(len(unidades)))
        rel_lider: float | None = None

        while candidatos and len(escolhidos) < self._max_unidades:
            melhor_idx = None
            melhor_mmr = float("-inf")
            for idx in candidatos:
                if escolhidos:
                    if rel_lider is not None and float(relevancias[idx]) < max(0.35, 0.58 * rel_lider):
                        continue
                    if sim_q is not None and sim_q_max is not None:
                        if float(sim_q[idx]) < max(0.32, sim_q_max - 0.14):
                            continue
                    if sim_uu is not None:
                        max_sim = max(float(sim_uu[idx, j]) for j in escolhidos)
                    else:
                        max_sim = max(_jaccard_tokens(u_toks[idx], u_toks[j]) for j in escolhidos)
                    jac = max(_jaccard_tokens(u_toks[idx], u_toks[j]) for j in escolhidos)
                    if max_sim >= 0.84 or jac >= 0.62:
                        continue
                else:
                    max_sim = 0.0
                mmr = self._mmr_lambda * float(relevancias[idx]) - (1.0 - self._mmr_lambda) * max_sim
                if mmr > melhor_mmr:
                    melhor_mmr = mmr
                    melhor_idx = idx
            if melhor_idx is None:
                break
            candidatos.remove(melhor_idx)
            tam = len(unidades[melhor_idx].texto) + 16
            if escolhidos and usados_chars + tam > self._orcamento_resposta_chars:
                continue
            if rel_lider is None:
                rel_lider = float(relevancias[melhor_idx])
            escolhidos.append(melhor_idx)
            usados_chars += tam

        return [(unidades[i], float(relevancias[i])) for i in escolhidos]

    def _realizar_resposta(
        self, pergunta: str, selecionadas: list[tuple[_Unidade, float]]
    ) -> str:
        if not selecionadas:
            return SEM_RESPOSTA
        q_norm = _normalizar_ascii(pergunta)
        pede_lista = bool(_RE_INT_LISTA.search(q_norm))

        # A primeira unidade mais relevante abre a resposta; demais seguem em ordem
        # natural de bloco/posição para leitura fluida e sem saltos.
        lider, _ = selecionadas[0]
        restantes = [u for u, _ in selecionadas[1:]]
        restantes.sort(key=lambda u: (u.pos_bloco, u.pos_unidade))

        def _citar(u: _Unidade) -> str:
            txt = u.texto.rstrip()
            if txt.endswith((".", "!", "?", ";")):
                return f"{txt[:-1]} [Fonte {u.fonte_n}]{txt[-1]}"
            return f"{txt} [Fonte {u.fonte_n}]."

        # Se todas (ou maioria) forem itens de lista e a pergunta pedir lista/critérios
        n_itens = sum(1 for u, _ in selecionadas if u.tipo == "item")
        if pede_lista and n_itens >= 2 and lider.tipo == "item":
            ordenados = [u for u, _ in selecionadas]
            ordenados.sort(key=lambda u: (u.pos_bloco, u.pos_unidade))
            linhas = [f"- {_citar(u)}" for u in ordenados]
            return "\n".join(linhas)

        partes: list[str] = [_citar(lider)]
        if restantes:
            if len(restantes) == 1 and restantes[0].tipo == "prosa" and lider.tipo == "prosa":
                partes.append(_citar(restantes[0]))
                return " ".join(partes)
            bullets = [f"- {_citar(u)}" for u in restantes]
            partes.append("\n".join(bullets))
        return "\n\n".join(partes)

    def sintetizar(self, pergunta: str, contexto: str) -> str:
        blocos = _parsear_blocos(contexto)
        if not blocos:
            return SEM_RESPOSTA
        unidades = _segmentar_unidades(blocos)
        if not unidades:
            return SEM_RESPOSTA
        selecionadas = self._selecionar_unidades(pergunta, unidades)
        return self._realizar_resposta(pergunta, selecionadas)

    def chat(
        self,
        mensagens: list[dict[str, Any]],
        max_tokens: int = 2048,
        *,
        deadline: float | None = None,
    ) -> str:
        _ = (max_tokens, deadline)
        contexto, pergunta = _extrair_contexto_e_pergunta(mensagens)
        if not contexto:
            return "ok" if pergunta.lower() == "ok" else SEM_RESPOSTA
        return self.sintetizar(pergunta, contexto)

    def chat_stream(
        self,
        mensagens: list[dict[str, Any]],
        max_tokens: int = 2048,
        *,
        deadline: float | None = None,
    ) -> Iterator[str]:
        texto = self.chat(mensagens, max_tokens=max_tokens, deadline=deadline)
        if not texto:
            return
        linhas = texto.splitlines(keepends=True)
        for linha in linhas:
            yield linha


class ClienteGeracaoAuto:
    """Usa o LLM primário quando disponível e cai automaticamente para QFMDS em falha/ausência."""

    def __init__(self, primario: ClienteLLMProtocol, fallback: SintetizadorQFMDS) -> None:
        self._primario = primario
        self._fallback = fallback

    def disponivel(self, timeout: float = 5.0) -> bool:
        _ = timeout
        return True

    def llm_primario_disponivel(self, timeout: float = 2.0) -> bool:
        return self._primario.disponivel(timeout=timeout)

    def chat(
        self,
        mensagens: list[dict[str, Any]],
        max_tokens: int = 2048,
        *,
        deadline: float | None = None,
    ) -> str:
        try:
            return self._primario.chat(mensagens, max_tokens=max_tokens, deadline=deadline)
        except LlmIndisponivel as exc:
            log.warning("geracao_modo=auto: LLM indisponível (%s); usando fallback QFMDS.", exc)
            return self._fallback.chat(mensagens, max_tokens=max_tokens, deadline=deadline)

    def chat_stream(
        self,
        mensagens: list[dict[str, Any]],
        max_tokens: int = 2048,
        *,
        deadline: float | None = None,
    ) -> Iterator[str]:
        emitiu = False
        try:
            for chunk in self._primario.chat_stream(mensagens, max_tokens=max_tokens, deadline=deadline):
                emitiu = True
                yield chunk
        except LlmIndisponivel as exc:
            if emitiu:
                raise
            log.warning("geracao_modo=auto (stream): LLM indisponível (%s); usando fallback QFMDS.", exc)
            yield from self._fallback.chat_stream(mensagens, max_tokens=max_tokens, deadline=deadline)


__all__ = ["ClienteGeracaoAuto", "SintetizadorQFMDS"]
