"""Inferência em duas passagens; o chamador fornece apenas texto e contexto."""

import torch

from .contrato_nlu_unificado import EntradaNLU, decisoes_para_versao
from .decodificacao_nlu import LimiaresNLU, decodificar, extrair_embedding_pergunta, extrair_spans
from .tokens_nlu import preparar_entrada


@torch.no_grad()
def inferir_preparado(
    modelo,
    entrada: EntradaNLU,
    tokens: dict,
    limiares: LimiaresNLU,
    *,
    decodificacao_dag: bool = False,
    decodificacao_global_dag: bool = False,
    absorver_spans_ponte: bool = False,
    fallback_por_componente: bool = False,
    codificado: tuple[torch.Tensor, torch.Tensor] | None = None,
    versao_contrato: str | None = None,
    temperatura_decisao: float = 1.0,
    incluir_embeddings_spans: bool = False,
    incluir_embedding_pergunta: bool = False,
):
    """Retorna anotação e logits; reutiliza estados do encoder quando o modelo suporta."""
    versao_modelo = getattr(modelo, "versao_contrato", "1.0.0")
    versao = versao_modelo if versao_contrato is None else versao_contrato
    decisoes_para_versao(versao)
    if versao != versao_modelo:
        raise ValueError("versão do modelo incompatível com inferência")
    opcoes = {
        "versao_contrato": versao,
        "decodificacao_dag": decodificacao_dag,
        "decodificacao_global_dag": decodificacao_global_dag,
        "absorver_spans_ponte": absorver_spans_ponte,
        "fallback_por_componente": fallback_por_componente,
        "temperatura_decisao": temperatura_decisao,
    }
    if tokens["excesso"]:
        return decodificar(entrada, tokens, {}, limiares, **opcoes), None, []
    modo = modelo.training
    modelo.eval()
    try:
        dispositivo = next(modelo.parameters()).device
        argumentos = {k: tokens[k].to(dispositivo) for k in ("input_ids", "attention_mask", "ordem_global")}
        if codificado is not None or (hasattr(modelo, "codificar_tokens") and hasattr(modelo, "prever_spans")):
            estados, bio = codificado if codificado is not None else modelo.codificar_tokens(**argumentos)
            primeira = {"bio": bio}
            emb_pergunta = extrair_embedding_pergunta(estados, tokens) if incluir_embedding_pergunta else None
            if emb_pergunta is not None:
                primeira["embedding_pergunta"] = emb_pergunta
            try:
                spans = extrair_spans(entrada, tokens, bio, limiares)
            except ValueError:
                return decodificar(entrada, tokens, primeira, limiares, **opcoes), primeira, []
            if incluir_embeddings_spans and hasattr(modelo, "prever_spans_e_embeddings"):
                saidas_spans, emb_spans = modelo.prever_spans_e_embeddings(estados, spans)
                segunda = {"bio": bio, **saidas_spans, "embeddings_spans": emb_spans}
            else:
                segunda = {"bio": bio, **modelo.prever_spans(estados, spans)}
            if emb_pergunta is not None:
                segunda["embedding_pergunta"] = emb_pergunta
            return decodificar(entrada, tokens, segunda, limiares, **opcoes), segunda, spans

        primeira = modelo(**argumentos, spans=[])
        try:
            spans = extrair_spans(entrada, tokens, primeira["bio"], limiares)
        except ValueError:
            return decodificar(entrada, tokens, primeira, limiares, **opcoes), primeira, []
        segunda = modelo(**argumentos, spans=spans)
        # A decisão estrutural é da primeira passagem, não uma nova divisão.
        segunda["bio"] = primeira["bio"]
        return decodificar(entrada, tokens, segunda, limiares, **opcoes), segunda, spans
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
    decodificacao_global_dag: bool = False,
    absorver_spans_ponte: bool = False,
    fallback_por_componente: bool = False,
    data_referencia: str | None = None,
    temperatura_decisao: float = 1.0,
):
    tokens = preparar_entrada(
        entrada,
        tokenizer,
        limite=limite,
        orcamento_tokens=orcamento_tokens,
        data_referencia=data_referencia,
    )
    return inferir_preparado(
        modelo,
        entrada,
        tokens,
        limiares,
        decodificacao_dag=decodificacao_dag,
        decodificacao_global_dag=decodificacao_global_dag,
        absorver_spans_ponte=absorver_spans_ponte,
        fallback_por_componente=fallback_por_componente,
        temperatura_decisao=temperatura_decisao,
    )[0]


@torch.no_grad()
def inferir_lote_preparado(
    modelo,
    entradas: list[EntradaNLU],
    tokens_lote: list[dict],
    limiares: LimiaresNLU,
    *,
    decodificacao_dag: bool = False,
    decodificacao_global_dag: bool = False,
    absorver_spans_ponte: bool = False,
    fallback_por_componente: bool = False,
    tamanho_lote: int = 32,
    temperatura_decisao: float = 1.0,
) -> list[tuple]:
    """Inferência em lote reutilizando uma passada do encoder por mini-lote."""
    if len(entradas) != len(tokens_lote):
        raise ValueError("entradas e tokens_lote devem ter o mesmo tamanho")
    if isinstance(tamanho_lote, bool) or not isinstance(tamanho_lote, int) or tamanho_lote < 1:
        raise ValueError("tamanho_lote deve ser inteiro >= 1")
    if not entradas:
        return []

    modo = modelo.training
    modelo.eval()
    try:
        codificados: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(entradas)
        if hasattr(modelo, "codificar_lote_tokens"):
            dispositivo = next(modelo.parameters()).device
            indices_validos = [i for i, tok in enumerate(tokens_lote) if not tok["excesso"]]
            for pos in range(0, len(indices_validos), tamanho_lote):
                sub_indices = indices_validos[pos : pos + tamanho_lote]
                lote_tensores = [
                    {k: tokens_lote[i][k].to(dispositivo) for k in ("input_ids", "attention_mask", "ordem_global")}
                    for i in sub_indices
                ]
                for idx_orig, cod in zip(sub_indices, modelo.codificar_lote_tokens(lote_tensores), strict=True):
                    codificados[idx_orig] = cod

        return [
            inferir_preparado(
                modelo,
                entrada,
                tok,
                limiares,
                decodificacao_dag=decodificacao_dag,
                decodificacao_global_dag=decodificacao_global_dag,
                absorver_spans_ponte=absorver_spans_ponte,
                fallback_por_componente=fallback_por_componente,
                codificado=cod,
                temperatura_decisao=temperatura_decisao,
            )
            for entrada, tok, cod in zip(entradas, tokens_lote, codificados, strict=True)
        ]
    finally:
        modelo.train(modo)
