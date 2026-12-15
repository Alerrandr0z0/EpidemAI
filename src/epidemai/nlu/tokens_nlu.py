"""Tokenização com offsets e blocos sem truncamento.

Exige tokenizer fast com ``return_offsets_mapping``. Espaços nas bordas de um
token que também contém texto não pertencem ao seu trecho semântico; os IDs e
tokens permanecem intactos. Sem offsets confiáveis, falha em vez de aproximar.
"""

from __future__ import annotations

import torch

from .contrato_nlu_unificado import EntradaNLU, montar_blocos_entrada, normalizar_offsets_tokens


def _codificar_bruto(tokenizer, texto: str) -> tuple[list[int], list[tuple[int, int]]]:
    try:
        codificacao = tokenizer(
            texto,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
    except (TypeError, NotImplementedError, KeyError) as exc:
        raise ValueError("tokenizer fast com offsets é obrigatório") from exc

    ids = codificacao["input_ids"]
    offsets = codificacao["offset_mapping"]
    if ids and isinstance(ids[0], list):
        ids, offsets = ids[0], offsets[0]
    if not ids:
        raise ValueError("segmento sem tokens")
    if len(ids) != len(offsets):
        raise ValueError("tokens e offsets com tamanhos diferentes")
    return list(ids), list(offsets)


def _codificar(
    tokenizer,
    texto: str,
    *,
    quebrar_digitos_datas: bool = False,
) -> tuple[list[int], list[tuple[int, int]]]:
    ids, offsets = _codificar_bruto(tokenizer, texto)
    return normalizar_offsets_tokens(
        texto,
        ids,
        offsets,
        quebrar_digitos_datas=quebrar_digitos_datas,
        codificar_trecho=lambda sub: _codificar_bruto(tokenizer, sub)[0],
    )


def _especiais_bloco(tokenizer) -> tuple[int, int]:
    if tokenizer.num_special_tokens_to_add(pair=False) != 2:
        raise ValueError("tokenizer deve adicionar exatamente dois tokens especiais")
    if tokenizer.cls_token_id is not None and tokenizer.sep_token_id is not None:
        return int(tokenizer.cls_token_id), int(tokenizer.sep_token_id)
    if getattr(tokenizer, "bos_token_id", None) is not None and getattr(tokenizer, "eos_token_id", None) is not None:
        return int(tokenizer.bos_token_id), int(tokenizer.eos_token_id)
    raise ValueError("tokenizer deve usar CLS/SEP ou BOS/EOS")


def preparar_entrada(
    entrada: EntradaNLU,
    tokenizer,
    *,
    limite: int,
    orcamento_tokens: int,
    data_referencia: str | None = None,
    quebrar_digitos_datas: bool = False,
) -> dict:
    """Monta blocos de até ``limite`` tokens, com offsets semânticos no original."""
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("tokenizer fast com offsets é obrigatório")
    id_inicio, id_fim = _especiais_bloco(tokenizer)
    id_pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    blocos = montar_blocos_entrada(
        entrada,
        lambda texto: _codificar(tokenizer, texto, quebrar_digitos_datas=quebrar_digitos_datas),
        id_inicio=id_inicio,
        id_fim=id_fim,
        id_pad=id_pad,
        limite=limite,
        orcamento_tokens=orcamento_tokens,
        data_referencia=data_referencia,
    )
    return {
        "input_ids": torch.tensor(blocos["input_ids"], dtype=torch.long),
        "attention_mask": torch.tensor(blocos["attention_mask"], dtype=torch.long),
        "ordem_global": torch.tensor(blocos["ordem_global"], dtype=torch.long),
        "mapa_tokens": blocos["mapa_tokens"],
        "excesso": blocos["excesso"],
    }
