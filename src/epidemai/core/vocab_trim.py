"""Poda determinística de vocabulário (Vocabulary Trimming Tier 1: charset PT-BR/EN)."""
from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

CARACTERES_EXTRAS_PT_MEDICO: frozenset[str] = frozenset(
    "áàâãéêíóôõúçüÁÀÂÃÉÊÍÓÔÕÚÇÜñÑºªµ°±²³¹¼½¾×÷§«»–—•·…‘’“”€£¥≤≥≠≈∞αβγδλμσπΔΩ"
)


@dataclass(frozen=True, slots=True)
class ResultadoPodaVocab:
    """Resultado imutável de poda de um ``tokenizer.json`` (Unigram ou BPE)."""

    tokenizer_json: dict[str, Any]
    old_to_new: dict[int, int]
    kept_old_ids: tuple[int, ...]
    vocab_original: int
    vocab_podado: int


def eh_token_charset_pt_en(token: str) -> bool:
    """Retorna True se o token pertence ao charset seguro PT-BR/EN + símbolos médicos."""
    if token.startswith("<0x") and token.endswith(">") and len(token) == 6:
        return True
    limpo = token.replace("▁", "").replace("Ġ", "").replace("Ċ", "")
    if not limpo:
        return True
    for ch in limpo:
        codigo = ord(ch)
        if 32 <= codigo <= 126 or ch in "\t\n\r" or ch in CARACTERES_EXTRAS_PT_MEDICO:
            continue
        return False
    return True


def _eh_byte_fallback(token: str) -> bool:
    return token.startswith("<0x") and token.endswith(">") and len(token) == 6


def _atualizar_post_processor(tj: dict[str, Any], old_to_new: dict[int, int]) -> None:
    pp = tj.get("post_processor")
    if not isinstance(pp, dict):
        return
    sp_map = pp.get("special_tokens")
    if not isinstance(sp_map, dict):
        return
    for sp in sp_map.values():
        if isinstance(sp, dict) and isinstance(sp.get("ids"), list):
            sp["ids"] = [old_to_new[i] for i in sp["ids"] if i in old_to_new]


def podar_tokenizer_unigram_json(
    tokenizer_json: dict[str, Any],
    *,
    ids_obrigatorios: Iterable[int] = (),
) -> ResultadoPodaVocab:
    """Poda um ``tokenizer.json`` Unigram mantendo charset PT/EN e todos tokens especiais."""
    model = tokenizer_json.get("model")
    if not isinstance(model, dict) or model.get("type") != "Unigram":
        raise ValueError("tokenizer_json não é do tipo Unigram")

    vocab_list: list[Any] = model["vocab"]
    added_list: list[dict[str, Any]] = tokenizer_json.get("added_tokens", [])
    unk_id = int(model.get("unk_id", 3))
    n_base = len(vocab_list)

    keep_base: set[int] = {0, 1, 2, 3, unk_id}
    for tid in ids_obrigatorios:
        if 0 <= int(tid) < n_base:
            keep_base.add(int(tid))
    for t in added_list:
        tid = int(t["id"])
        if 0 <= tid < n_base:
            keep_base.add(tid)
    for idx, entry in enumerate(vocab_list):
        piece = str(entry[0])
        if _eh_byte_fallback(piece) or eh_token_charset_pt_en(piece):
            keep_base.add(idx)

    base_sorted = sorted(keep_base)
    old_to_new: dict[int, int] = {}
    new_vocab: list[Any] = []
    for old_id in base_sorted:
        old_to_new[old_id] = len(new_vocab)
        new_vocab.append(vocab_list[old_id])

    new_added: list[dict[str, Any]] = []
    for t in added_list:
        old_id = int(t["id"])
        if old_id < n_base and old_id in old_to_new:
            nt = dict(t)
            nt["id"] = old_to_new[old_id]
            new_added.append(nt)

    extra_added = sorted(
        [t for t in added_list if int(t["id"]) >= n_base],
        key=lambda x: int(x["id"]),
    )
    next_id = len(new_vocab)
    for t in extra_added:
        old_id = int(t["id"])
        old_to_new[old_id] = next_id
        nt = dict(t)
        nt["id"] = next_id
        new_added.append(nt)
        next_id += 1

    kept_old_ids = tuple(
        old_id for old_id, _ in sorted(old_to_new.items(), key=lambda kv: kv[1])
    )
    if len(kept_old_ids) != next_id or len(set(old_to_new.values())) != next_id:
        raise ValueError("mapeamento Unigram inconsistente após poda")

    tj_new = deepcopy(tokenizer_json)
    tj_new["model"]["vocab"] = new_vocab
    tj_new["model"]["unk_id"] = old_to_new[unk_id]
    tj_new["added_tokens"] = new_added
    _atualizar_post_processor(tj_new, old_to_new)

    v_orig = max(n_base, max((int(t["id"]) for t in added_list), default=-1) + 1)
    return ResultadoPodaVocab(
        tokenizer_json=tj_new,
        old_to_new=old_to_new,
        kept_old_ids=kept_old_ids,
        vocab_original=v_orig,
        vocab_podado=next_id,
    )


def podar_tokenizer_bpe_json(
    tokenizer_json: dict[str, Any],
    *,
    ids_obrigatorios: Iterable[int] = (),
) -> ResultadoPodaVocab:
    """Poda um ``tokenizer.json`` BPE preservando fecho transitivo de ``merges``."""
    model = tokenizer_json.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        raise ValueError("tokenizer_json não é do tipo BPE")

    vocab: dict[str, int] = model["vocab"]
    merges: list[Any] = model.get("merges", [])
    added_list: list[dict[str, Any]] = tokenizer_json.get("added_tokens", [])
    inv_vocab = {int(i): s for s, i in vocab.items()}

    obrig_set = {int(i) for i in ids_obrigatorios}
    added_ids = {int(t["id"]) for t in added_list}
    kept_strs: set[str] = {
        s
        for s, i in vocab.items()
        if int(i) in obrig_set
        or int(i) in added_ids
        or _eh_byte_fallback(s)
        or eh_token_charset_pt_en(s)
    }

    pares_merge: list[tuple[str, str, Any]] = []
    for m in merges:
        if isinstance(m, list) and len(m) == 2:
            pares_merge.append((str(m[0]), str(m[1]), m))
        elif isinstance(m, str) and " " in m:
            a, b = m.split(" ", 1)
            pares_merge.append((a, b, m))

    mudou = True
    while mudou:
        mudou = False
        for a, b, _ in pares_merge:
            if (a + b) in kept_strs:
                if a not in kept_strs:
                    kept_strs.add(a)
                    mudou = True
                if b not in kept_strs:
                    kept_strs.add(b)
                    mudou = True

    kept_old_ids = tuple(sorted(int(vocab[s]) for s in kept_strs if s in vocab))
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(kept_old_ids)}
    new_vocab = {inv_vocab[old_id]: new_id for old_id, new_id in old_to_new.items()}
    new_merges = [
        orig
        for a, b, orig in pares_merge
        if a in new_vocab and b in new_vocab and (a + b) in new_vocab
    ]
    new_added: list[dict[str, Any]] = []
    for t in added_list:
        old_id = int(t["id"])
        if old_id in old_to_new:
            nt = dict(t)
            nt["id"] = old_to_new[old_id]
            new_added.append(nt)

    tj_new = deepcopy(tokenizer_json)
    tj_new["model"]["vocab"] = new_vocab
    tj_new["model"]["merges"] = new_merges
    tj_new["added_tokens"] = new_added
    _atualizar_post_processor(tj_new, old_to_new)

    return ResultadoPodaVocab(
        tokenizer_json=tj_new,
        old_to_new=old_to_new,
        kept_old_ids=kept_old_ids,
        vocab_original=len(vocab),
        vocab_podado=len(new_vocab),
    )


__all__ = [
    "CARACTERES_EXTRAS_PT_MEDICO",
    "ResultadoPodaVocab",
    "eh_token_charset_pt_en",
    "podar_tokenizer_bpe_json",
    "podar_tokenizer_unigram_json",
]
