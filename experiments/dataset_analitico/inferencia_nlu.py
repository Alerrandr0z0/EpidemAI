"""Inferência em duas passagens; o chamador fornece apenas texto e contexto."""

import torch

from .contrato_nlu_unificado import EntradaNLU
from .decodificacao_nlu import LimiaresNLU, decodificar, extrair_spans
from .tokens_nlu import preparar_entrada


@torch.no_grad()
def inferir_preparado(
    modelo,
    entrada: EntradaNLU,
    tokens: dict,
    limiares: LimiaresNLU,
    *,
    decodificacao_dag: bool = False,
):
    """Retorna anotação e logits; reutiliza estados do encoder quando o modelo suporta."""
    if tokens["excesso"]:
        return decodificar(entrada, tokens, {}, limiares, decodificacao_dag=decodificacao_dag), None, []
    modo = modelo.training
    modelo.eval()
    try:
        dispositivo = next(modelo.parameters()).device
        argumentos = {k: tokens[k].to(dispositivo) for k in ("input_ids", "attention_mask", "ordem_global")}
        if hasattr(modelo, "codificar_tokens") and hasattr(modelo, "prever_spans"):
            estados, bio = modelo.codificar_tokens(**argumentos)
            primeira = {"bio": bio}
            try:
                spans = extrair_spans(entrada, tokens, bio, limiares)
            except ValueError:
                return decodificar(entrada, tokens, primeira, limiares, decodificacao_dag=decodificacao_dag), primeira, []
            segunda = {"bio": bio, **modelo.prever_spans(estados, spans)}
            return decodificar(entrada, tokens, segunda, limiares, decodificacao_dag=decodificacao_dag), segunda, spans

        primeira = modelo(**argumentos, spans=[])
        try:
            spans = extrair_spans(entrada, tokens, primeira["bio"], limiares)
        except ValueError:
            return decodificar(entrada, tokens, primeira, limiares, decodificacao_dag=decodificacao_dag), primeira, []
        segunda = modelo(**argumentos, spans=spans)
        # A decisão estrutural é da primeira passagem, não uma nova divisão.
        segunda["bio"] = primeira["bio"]
        return decodificar(entrada, tokens, segunda, limiares, decodificacao_dag=decodificacao_dag), segunda, spans
    finally:
        modelo.train(modo)


def prever_entrada(
    modelo,
    entrada: EntradaNLU,
    tokenizer,
    *,
    limite: int,
    orcamento_tokens: int,
    limiares: LimiaresNLU,
    decodificacao_dag: bool = False,
):
    tokens = preparar_entrada(entrada, tokenizer, limite=limite, orcamento_tokens=orcamento_tokens)
    return inferir_preparado(modelo, entrada, tokens, limiares, decodificacao_dag=decodificacao_dag)[0]
