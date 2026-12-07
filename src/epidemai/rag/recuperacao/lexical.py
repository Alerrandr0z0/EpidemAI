r"""
BM25 LEXICAL — o recuperador esparso, de verdade (§25 do plano)
===============================================================

O "BM25" anterior era o FTS5 com termos unidos por `OR`: sem stemming
("notificação" não casava com "notificado"), sem controle de IDF, e o `?`
da pergunta derrubava a busca para lista vazia (só apareceu ao medir).
Não era BM25 em sentido nenhum.

Este módulo implementa a recuperação lexical sobre a MESMA fonte do denso
— a tabela `chunks` — com:

  biblioteca .... bm25s (Lucene BM25 exato, Kamphuis et al. ECIR 2020;
                  Lù, arXiv 2407.03618). Matriz esparsa, ~0,1 ms/query aqui
  tokenização ... sem_acento -> \b\w\w+\b (preserva "dt_sin_pri", "srag",
                  e os dígitos de "cid10")
  stopwords ..... lista PT de FUNÇÃO pura (de/da/o/que/já...), NÃO palavras
                  de conteúdo: tirar "caso" de "definição de caso de dengue"
                  mudaria a consulta, não o ruído
  stemming ...... Snowball PT (PyStemmer) com a dobra de acento DEPOIS do
                  stem — a ordem invertida quebra regras de sufixo
                  ("notificação" não casava "notificado"; bug corrigido em
                  2026-10-16, ver _stemmer_portugues)

Medido em data/sweep/idx_450.db (2190 chunks, 19 perguntas com gabarito
verificado — o MESMO protocolo de todas as decisões deste projeto):

  texto(ctx)+stem+stop   @1 52,6  @3 57,9  @5 63,2  @20 89,5  @50 100,0
  texto(ctx) sem stem    @1 36,8  @3 57,9  @5 63,2  @20 89,5  @50  94,7
  titulo+corpo+stem      @1 42,1  @3 63,2  @5 63,2  @20 84,2  @50 100,0

O stemming vale +15,8 pp no @1 e leva o @50 a 100% (com a ordem correta de
dobra/stem — ver _stemmer_portugues). O alvo é `texto`, o mesmo campo que o
denso embute: o prefixo de contexto (Contextual Retrieval) beneficia os
dois canais.

  build ~0,5 s (uma vez), query ~0,1 ms — o denso custa ~83 ms/query.
  Por isso NÃO há cache em disco: 0,5 s não justifica o conceito.

k1=1,5 e b=0,75 são os defaults do Lucene/IR book e NÃO foram afinados —
19 perguntas não sustentam tuning de 2 hiperparâmetros (mesma regra que
mantém o RRF com k=60 em vez de pesos treinados).

Exemplo que justifica o canal: "Qual o prazo para notificar um caso de
SRAG?" — o gabarito é o chunk cujo título é ` QUANDO NOTIFICAR?` e cujo
corpo diz "notificados dentro do prazo de 24 horas". O denso (bekko) põe
esse chunk no rank 50; o BM25, no 10.
"""
from __future__ import annotations

import logging
import threading

import numpy as np

log = logging.getLogger(__name__)

# Stopwords PT-BR de FUNÇÃO (lista NLTK, 203 itens). Sem acento porque a
# tokenização normaliza antes de consultar a lista.
_STOPWORDS_PT = (
    "de", "a", "o", "que", "e", "do", "da", "em", "um", "para", "com",
    "não", "uma", "os", "no", "se", "na", "por", "mais", "as", "dos",
    "como", "mas", "ao", "ele", "das", "à", "seu", "sua", "ou", "quando",
    "muito", "nos", "já", "eu", "também", "só", "pelo", "pela", "até",
    "isso", "ela", "entre", "depois", "sem", "mesmo", "aos", "seus",
    "quem", "nas", "me", "esse", "eles", "você", "essa", "num", "nem",
    "suas", "meu", "às", "minha", "numa", "pelos", "elas", "qual", "nós",
    "lhe", "deles", "essas", "esses", "pelas", "este", "dele", "tu", "te",
    "vocês", "vos", "lhes", "meus", "minhas", "teu", "tua", "teus", "tuas",
    "nosso", "nossa", "nossos", "nossas", "dela", "delas", "esta", "estes",
    "estas", "aquele", "aquela", "aqueles", "aquelas", "isto", "aquilo",
    "estou", "está", "estamos", "estão", "estive", "esteve", "estivemos",
    "estiveram", "estava", "estávamos", "estavam", "estivera",
    "estivéramos", "esteja", "estejamos", "estejam", "estivesse",
    "estivéssemos", "estivessem", "estiver", "estivermos", "estiverem",
    "hei", "há", "havemos", "hão", "houve", "houvemos", "houveram",
    "houvera", "houvéramos", "haja", "hajamos", "hajam", "houvesse",
    "houvéssemos", "houvessem", "houver", "houvermos", "houverem",
    "houverei", "houveremos", "houverão", "houveria", "houveríamos",
    "houveriam", "sou", "somos", "são", "era", "éramos", "eram", "fui",
    "foi", "fomos", "foram", "fora", "fôramos", "seja", "sejamos",
    "sejam", "fosse", "fôssemos", "fossem", "for", "formos", "forem",
    "serei", "seremos", "serão", "seria", "seríamos", "seriam", "tenho",
    "tem", "temos", "tém", "tinha", "tínhamos", "tinham", "tive", "teve",
    "tivemos", "tiveram", "tivera", "tivéramos", "tenha", "tenhamos",
    "tenham", "tivesse", "tivéssemos", "tivessem", "tiver", "tivermos",
    "tiverem", "terei", "teremos", "terão", "teria", "teríamos", "teriam",
)


from epidemai.core.texto import remover_acentos


def sem_acento(s: str) -> str:
    """Minúsculas sem diacríticos — a única normalização do índice.

    Fonte única para denso e lexical: o `avaliar.py` importa esta daqui.
    """
    return remover_acentos(s).lower()


# A lista é normalizada ANTES de virar conjunto — se ficasse com "não"/
# "está" acentuados, metade dela nunca casaria com o texto já dobrado.
STOPWORDS: frozenset[str] = frozenset(sem_acento(w) for w in _STOPWORDS_PT)

# `\b\w\w+\b` é o padrão do scikit-learn (e do bm25s): descarta tokens de
# 1 caractere, preserva underscore (dt_sin_pri) e dígitos (cid10, 24h -> 24).
TOKEN_PATTERN = r"(?u)\b\w\w+\b"


_STEMMER_LOCAL = threading.local()


def _stemmer_portugues():
    """Snowball PT (PyStemmer) com a dobra de acento DEPOIS do stem.

    A ordem é fácil de inverter e caro de errar: o Snowball PT decide
    sufixos olhando acento e cedilha ("ação", "ções", "ência"), então o
    acento tem que cair DEPOIS do stemming. Medido com a ordem invertida
    (dobrar antes de stemmar): "notificação" -> "notificaca" (regra
    quebrada) enquanto "notificado" -> "notific" — o MESMO lema virava dois
    termos e a consulta não casava o documento. Corrigido em 2026-10-16.
    """
    st = getattr(_STEMMER_LOCAL, "stemmer", None)
    if st is None:
        from Stemmer import Stemmer
        st = _STEMMER_LOCAL.stemmer = Stemmer("portuguese")

    def stem_fold(tokens: list[str]) -> list[str]:
        return [sem_acento(s) for s in st.stemWords(tokens)]

    return stem_fold


# A comparação de stopword acontece ANTES do stem, no token cru: aceitar a
# forma acentuada E a dobrada porque a pergunta do usuário chega das duas
# maneiras ("não" e "nao").
_STOP_UNIAO: frozenset[str] = STOPWORDS | frozenset(_STOPWORDS_PT)
_STOP_UNIAO_LIST: list[str] = list(_STOP_UNIAO)


def tokenizar(textos: list[str], com_stem: bool = True,
              com_ids: bool = True):
    """Tokeniza com a normalização do projeto. Usado no índice E na query —
    tokenização assimétrica é a forma mais fácil de fabricar 0% de recall.

    com_ids=True devolve o Tokenized (para indexar, precisa do vocab);
    com_ids=False devolve list[list[str]] (para consultar, basta o texto).
    """
    import bm25s
    if com_stem:
        # acentos INTACTOS: é o que o Snowball PT precisa para acertar sufixo
        entrada = list(textos)
        stemmer = _stemmer_portugues()
    else:
        # sem stem a dobra vem antes: "notificação" casa "notificacao"
        entrada = [sem_acento(t) for t in textos]
        stemmer = None
    return bm25s.tokenize(
        entrada, lower=True, token_pattern=TOKEN_PATTERN,
        stopwords=_STOP_UNIAO_LIST, stemmer=stemmer,
        return_ids=com_ids, show_progress=False, leave=True)


class BM25Lexical:
    """Índice BM25 em memória, alinhado aos ids da tabela `chunks`.

    Construído uma vez por processo (~0,5 s para 2190 chunks). Sem cache em
    disco de propósito: um arquivo a mais para economizar meio segundo é
    dívida de manutenção, não otimização.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75,
                 com_stem: bool = True):
        self.k1 = k1
        self.b = b
        self.com_stem = com_stem
        self._ids: list[int] = []
        self._vocab: dict[str, int] = {}
        self._bm25 = None
        self._indexado = False

    # ---------- indexação ----------
    def indexar(self, docs: list[tuple[int, str]]) -> None:
        """docs = [(chunk_id, texto)] na ordem que define o ranking."""
        import bm25s
        self._indexado = True
        self._ids = [i for i, _ in docs]
        if not docs:
            self._vocab = {}
            self._bm25 = None
            return
        tok = tokenizar([t for _, t in docs], self.com_stem, com_ids=True)
        self._vocab = dict(tok.vocab)
        b = bm25s.BM25(method="lucene", k1=self.k1, b=self.b)
        b.index(tok, show_progress=False)
        self._bm25 = b
        log.info("BM25 lucene k1=%.2f b=%.2f stem=%s: %d docs, %d termos",
                 self.k1, self.b, self.com_stem, len(self._ids),
                 len(self._vocab))

    def _query_ids(self, pergunta: str) -> list[int]:
        """Tokens da query -> ids do vocab DO CORPUS.

        Tokenizar a query com o próprio `tokenize` devolveria ids de um
        vocab novo (só da query), e o score sairia mapeado errado. Mapear
        token->id aqui em cima do `com_ids=False` evita essa armadilha.
        """
        tokens = tokenizar([pergunta], self.com_stem, com_ids=False)[0]
        return [self._vocab[t] for t in tokens if t in self._vocab]

    # ---------- busca ----------
    def buscar_scores(self, pergunta: str) -> np.ndarray | None:
        """Score BM25 de TODOS os chunks. None se nenhum termo da pergunta
        existe no corpus (não é erro: é pergunta fora do vocabulário)."""
        if not self._indexado:
            raise RuntimeError("BM25Lexical.indexar() não foi chamado")
        if self._bm25 is None:
            return None
        qids = self._query_ids(pergunta)
        if not qids:
            return None
        return self._bm25.get_scores_from_ids(qids)

    def buscar(self, pergunta: str, k: int) -> list[tuple[int, float]]:
        """Top-k (chunk_id, score), só com score > 0 (documento sem termo
        da query não é resultado, é ausência)."""
        if k <= 0:
            return []
        scores = self.buscar_scores(pergunta)
        if scores is None or len(scores) == 0:
            return []
        kk = min(k, len(scores))
        idx = np.argpartition(scores, -kk)[-kk:]
        idx = idx[np.argsort(scores[idx])[::-1]]
        return [(self._ids[i], float(scores[i])) for i in idx
                if scores[i] > 0]
