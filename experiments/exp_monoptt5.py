"""
MonoPTT5 — reranker T5 para português
=====================================
Comparação histórica standalone, não integrada ao runtime. Mantida para
reprodução manual; sua execução pode baixar pesos e requer índice e gabarito.

Não é um CrossEncoder do sentence-transformers: é T5ForConditionalGeneration.
O pipeline é o do MonoT5 original (Castelvecchi et al. 2021):

    entrada  : "Pergunta: {pergunta} Documento: {trecho} Relevante:"
    decoder  : apenas o token inicial
    score    : logit("Sim") - logit("Não")

A pontuação é um ÚNICO escalar por par, então o cross-encoder dá um score por
par também — a diferença é de arquitetura, não de contrato. Por isso dá para
comparar direto com o mmarco no mesmo pool.

Medido antes de rodar (importa, porque define o resultado esperado):
    n_positions = 512   (T5 usa posição RELATIVA, max_distance=128)
    chunks: mediana 302 tokens, p90 726, 25,4% acima de 512

Ou seja: o MonoPTT5 trunca uma fração maior ainda que o mmarco, porque
acrescenta o template e a pergunta ao orçamento. Se o teste der negativo, a
hipótese mais provável NÃO é "T5 é ruim" — é a janela, e é a mesma que
atinge o mmarco. Por isso o delta é reportado separado por tamanho de chunk.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from avaliar import carregar_casos
from epidemai.config import Settings
from epidemai.retrieval import Retriever

MODELO = "unicamp-dl/monoptt5-base"
TEMPLATE = "Pergunta: {query} Documento: {text} Relevante:"


class MonoT5:
    def __init__(self, nome: str = MODELO, janela: int = 512):
        self.tok = AutoTokenizer.from_pretrained(nome)
        self.mdl = AutoModelForSeq2SeqLM.from_pretrained(
            nome, dtype=torch.float32).eval()
        self.janela = janela
        # o MonoT5 original compara aprobabilidade dos dois tokens de verdade
        self.id_sim = self.tok.convert_tokens_to_ids("▁Sim")
        self.id_nao = self.tok.convert_tokens_to_ids("▁Não")
        if self.id_sim is None or self.id_sim < 0:
            raise RuntimeError(f"token Sim nao encontrado no vocab ({self.id_sim})")

    def score(self, pares: list[tuple[str, str]], batch: int = 4) -> np.ndarray:
        textos = [TEMPLATE.format(query=q, text=d) for q, d in pares]
        saida = []
        for i in range(0, len(textos), batch):
            b = self.tok(textos[i:i + batch], padding=True, truncation=True,
                         max_length=self.janela, return_tensors="pt")
            # O T5 exige o início do decoder explicitamente: sem isso ele
            # levanta "You must specify exactly one of input_ids or
            # inputs_embeds". Para ler o logit do PRIMEIRO token gerado,
            # alimenta-se só o start token (que para o T5 é o pad, id 0) e
            # olha a posição 0 da saída.
            dec_in = torch.zeros((b["input_ids"].shape[0], 1), dtype=torch.long)
            with torch.no_grad():
                dec = self.mdl(input_ids=b["input_ids"],
                               attention_mask=b["attention_mask"],
                               decoder_input_ids=dec_in).logits[:, 0, :]
            saida.append((dec[:, self.id_sim] - dec[:, self.id_nao]).float().numpy())
        return np.concatenate(saida) if saida else np.array([])


def main(gabarito: Path, db: Path, cache: Path) -> None:
    casos = carregar_casos(gabarito)
    r = Retriever(Settings(index_db=db, cache_dir=cache), carregar_modelo=False)
    r.carregar_embeddings()
    pool = [r.buscar_denso(c.pergunta, r.cfg.top_k_denso) for c in casos]

    lens = {i: len(t) for i, t in r.db.execute("SELECT id, texto FROM chunks")}

    base = {}
    for k in (1, 3, 5, 10, 20):
        base[k] = sum(1 for c, ids in zip(casos, pool)
                      if any(x in set(c.gabarito) for x in ids[:k]))
    n = len(casos)

    print("=" * 84)
    print(f"  MonoPTT5  ({len(casos)} perguntas, pool denso-20, gabarito v2)")
    print("=" * 84)
    print(f"  {'sistema':34} {'@1':>6} {'@3':>6} {'@5':>6} {'@10':>6} {'@20':>6}")
    print(f"  {'(sem rerank)':34} " +
          " ".join(f"{100*base[k]/n:6.1f}" for k in (1, 3, 5, 10, 20)))
    print(f"  {'mmarco PT 512 (referencia)':34} "
          f"{47.4:6.1f} {78.9:6.1f} {89.5:6.1f} {89.5:6.1f} {89.5:6.1f}")

    t0 = time.perf_counter()
    ce = MonoT5()
    carga = time.perf_counter() - t0
    print(f"\n  carregado em {carga:.1f}s | token Sim={ce.id_sim} Não={ce.id_nao} "
          f"| janela {ce.janela}")

    acertos = {k: 0 for k in (1, 3, 5, 10, 20)}
    por_grande = [0, 0]          # acertos (pool, rerank) nos chunks > 512 tok
    n_grande = 0
    t_total, n_pares, n_trunc = 0.0, 0, 0
    posicoes = []

    for c, ids in zip(casos, pool):
        textos = dict(r.db.execute(
            "SELECT id, texto FROM chunks WHERE id IN (%s)"
            % ",".join("?" * len(ids)), ids))
        pares = [(c.pergunta, textos.get(i, "")) for i in ids]
        n_trunc += sum(1 for q, d in pares
                       if len(ce.tok(TEMPLATE.format(query=q, text=d)).input_ids) > ce.janela)
        t0 = time.perf_counter()
        sc = ce.score(pares)
        t_total += time.perf_counter() - t0
        n_pares += len(pares)
        ordem = [ids[i] for i in sc.argsort()[::-1]]
        gab = set(c.gabarito)
        rank = next((i for i, x in enumerate(ordem, 1) if x in gab), None)
        posicoes.append(rank)
        for k in acertos:
            if rank and rank <= k:
                acertos[k] += 1
        if max((lens.get(g, 0) for g in gab), default=0) > 512:
            n_grande += 1
            por_grande[0] += 1 if next(
                (i for i, x in enumerate(pool[casos.index(c)], 1) if x in gab), 99) <= 5 else 0
            por_grande[1] += 1 if rank and rank <= 5 else 0

    print(f"\n  {'MonoPTT5 512 PT':34} " +
          " ".join(f"{100*acertos[k]/n:6.1f}" for k in (1, 3, 5, 10, 20)))
    print(f"\n  custo .............. {1000*t_total/n_pares:.0f} ms/par  "
          f"({1000*t_total/n_pares*20:.0f} ms por consulta com pool de 20)")
    print(f"  pares truncados ... {n_trunc}/{n_pares} ({100*n_trunc/n_pares:.1f}%)")
    if n_grande:
        p, rr = por_grande
        print(f"\n  nos chunks do gabarito > 512 tokens (n={n_grande}):")
        print(f"    @5 pool {100*p/n_grande:.1f}%  ->  @5 rerank {100*rr/n_grande:.1f}%  "
              f"({100*(rr-p)/n_grande:+.1f}pp)")
    print(f"\n  posicoes: {posicoes}")


if __name__ == "__main__":
    main(Path("data/perguntas_dominio_v2.json"), Path("data/epidemai_v5.db"),
         Path("data/cache"))
