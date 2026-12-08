"""Tokenização com offsets e blocos sem truncamento.

Exige tokenizer fast com ``return_offsets_mapping``. Espaços nas bordas de um
token que também contém texto não pertencem ao seu trecho semântico; os IDs e
tokens permanecem intactos. Sem offsets confiáveis, falha em vez de aproximar.
"""

from __future__ import annotations

import torch

from .contrato_nlu_unificado import EntradaNLU, expandir_digitos_datas, segmentos_entrada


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
    normalizados = []
    for inicio, fim in offsets:
        if not (0 <= inicio < fim <= len(texto)):
            raise ValueError("offset de token inválido")
        # Tokens que são inteiramente espaço mantêm seu intervalo para não
        # remover tokens nem introduzir offsets vazios.
        if texto[inicio:fim].strip():
            while inicio < fim and texto[inicio].isspace():
                inicio += 1
            while fim > inicio and texto[fim - 1].isspace():
                fim -= 1
        normalizados.append((inicio, fim))
    if quebrar_digitos_datas:
        return expandir_digitos_datas(
            texto,
            ids,
            normalizados,
            lambda sub: _codificar_bruto(tokenizer, sub)[0],
        )
    return ids, normalizados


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
    """Monta blocos de até ``limite`` tokens, com offsets semânticos no original.

    O contexto (eventual ``data_referencia`` e histórico) vem antes da pergunta,
    com SEP entre segmentos. Tokens especiais e padding não recebem índice global.
    Exceder o orçamento é sinalizado, nunca truncado.
    """
    if isinstance(limite, bool) or not isinstance(limite, int) or limite < 3:
        raise ValueError("limite deve ser inteiro >= 3")
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("tokenizer fast com offsets é obrigatório")
    if isinstance(orcamento_tokens, bool) or not isinstance(orcamento_tokens, int) or orcamento_tokens <= 0:
        raise ValueError("orçamento deve ser inteiro positivo")
    id_inicio, id_fim = _especiais_bloco(tokenizer)

    segmentos = segmentos_entrada(entrada, data_referencia=data_referencia)

    itens: list[tuple[int, dict | None]] = []
    global_ = 0
    for indice, (fonte, texto) in enumerate(segmentos):
        if indice:
            itens.append((id_fim, None))
        ids, offsets = _codificar(
            tokenizer, texto, quebrar_digitos_datas=quebrar_digitos_datas
        )
        for id_, (inicio, fim) in zip(ids, offsets, strict=True):
            itens.append((id_, {
                "fonte": fonte,
                "inicio": inicio,
                "fim": fim,
                "texto": texto[inicio:fim],
                "global": global_,
            }))
            global_ += 1

    if not itens:
        raise ValueError("entrada sem tokens")

    capacidade = limite - 2
    blocos = [itens[i:i + capacidade] for i in range(0, len(itens), capacidade)]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    ordem_global: list[list[int]] = []
    mapa_tokens: list[list[dict | None]] = []
    tokens_reais = 0

    for bloco in blocos:
        ids_bloco = [id_inicio, *[item[0] for item in bloco], id_fim]
        ordem_bloco = [-1, *[item[1]["global"] if item[1] else -1 for item in bloco], -1]
        mapa_bloco = [None, *[item[1] for item in bloco], None]
        tokens_reais += len(ids_bloco)

        faltam = limite - len(ids_bloco)
        input_ids.append(ids_bloco + [pad] * faltam)
        attention_mask.append([1] * len(ids_bloco) + [0] * faltam)
        ordem_global.append(ordem_bloco + [-1] * faltam)
        mapa_tokens.append(mapa_bloco + [None] * faltam)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "ordem_global": torch.tensor(ordem_global, dtype=torch.long),
        "mapa_tokens": mapa_tokens,
        "excesso": tokens_reais > orcamento_tokens,
    }
