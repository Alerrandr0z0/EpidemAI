"""Estágio A — Operation Matching zero-shot via encoder semântico local (bekko)."""

from __future__ import annotations

import re

import numpy as np

from epidemai.consultas.catalogo import Catalogo, Operacao


def _texto_operacao(op: Operacao) -> str:
    recorte_pos = re.split(
        r"\bsem\s+(?:recortes?|estratifica[çc][ãa]o|detalhe)\b",
        op.recorte_publico,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    params = ", ".join(op.parametros.keys())
    return f"{op.rotulo}. {op.descricao} {recorte_pos} Parâmetros: {params}."


class PareadorOperacaoBekko:
    """Seleciona a operação mais compatível do catálogo usando embeddings locais."""

    def __init__(self, modelo_nome: str = "hotchpotch/bekko-embedding-v1-a25m") -> None:
        from sentence_transformers import SentenceTransformer

        self._modelo = SentenceTransformer(modelo_nome, local_files_only=True)
        self._cache_catalogo: dict[str, tuple[list[Operacao], np.ndarray]] = {}

    def selecionar(self, pergunta: str, catalogo: Catalogo) -> tuple[Operacao | None, float, float]:
        if not catalogo.operacoes:
            return None, 0.0, 0.0
        if len(catalogo.operacoes) == 1:
            op = catalogo.operacoes[0]
            chave = op.id + "|" + op.descricao
            if chave not in self._cache_catalogo:
                emb = self._modelo.encode([_texto_operacao(op)], normalize_embeddings=True)
                self._cache_catalogo[chave] = ([op], np.asarray(emb, dtype=np.float32))
            q_emb = np.asarray(self._modelo.encode([pergunta], normalize_embeddings=True), dtype=np.float32)
            score = float(np.dot(q_emb[0], self._cache_catalogo[chave][1][0]))
            return op, score, 1.0

        chave = "|".join(f"{o.id}:{o.descricao}" for o in catalogo.operacoes)
        if chave not in self._cache_catalogo:
            textos = [_texto_operacao(o) for o in catalogo.operacoes]
            embs = np.asarray(self._modelo.encode(textos, normalize_embeddings=True), dtype=np.float32)
            self._cache_catalogo[chave] = (list(catalogo.operacoes), embs)
        ops, op_embs = self._cache_catalogo[chave]
        q_emb = np.asarray(self._modelo.encode([pergunta], normalize_embeddings=True), dtype=np.float32)
        scores = (op_embs @ q_emb[0]).tolist()
        ordenado = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        best_idx, best_score = ordenado[0]
        second_score = ordenado[1][1] if len(ordenado) > 1 else 0.0
        return ops[best_idx], float(best_score), float(best_score - second_score)


def selecionar_operacao_mock(pergunta: str, catalogo: Catalogo) -> tuple[Operacao | None, float, float]:
    """Fallback determinístico leve para testes unitários sem modelo neural."""
    if not catalogo.operacoes:
        return None, 0.0, 0.0
    if len(catalogo.operacoes) == 1:
        return catalogo.operacoes[0], 1.0, 1.0
    low = pergunta.lower()
    melhor: tuple[int, Operacao] = (-1, catalogo.operacoes[0])
    for op in catalogo.operacoes:
        toks = set(re.findall(r"[a-z]{4,}", (op.rotulo + " " + op.descricao).lower()))
        hits = sum(1 for t in toks if t in low)
        if hits > melhor[0]:
            melhor = (hits, op)
    return melhor[1], float(melhor[0]), 1.0
