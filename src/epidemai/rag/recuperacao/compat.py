"""
Shims de compatibilidade entre modelos com `trust_remote_code` e o transformers 5.x
======================================================================================

Modelos publicados antes da reescrita 5.x do transformers trazem código remoto que
importa símbolos que mudaram de lugar. Sem isto, o modelo **não carrega**.

Hoje há um shim, para `jinaai/jina-reranker-v2-base-multilingual`:

  transformers 4.x   `create_position_ids_from_input_ids` era FUNÇÃO DE MÓDULO em
                     `transformers.models.xlm_roberta.modeling_xlm_roberta`.
  transformers 5.19  a MESMA função virou `@staticmethod` de
                     `XLMRobertaEmbeddings`, com assinatura idêntica
                     `(input_ids, padding_idx, past_key_values_length=0)`.

  O `embedding.py` do jina faz `from ... import create_position_ids_from_input_ids`,
  que falha com ImportError. A correção é reexpor o mesmo corpo de função no nível
  de módulo. Não é gambiarra de comportamento: é o mesmo corpo, só mudado de endereço.

Este shim é inerte para qualquer outro modelo — só age se o símbolo estiver ausente.

E um segundo conjunto, para `Alibaba-NLP/gte-multilingual-reranker-base`, aplicado
**depois** de o modelo existir (`consertar_gte`). Ver §39: o `IndexError` de RoPE que
o fez ser arquivado no §33 era só o primeiro sintoma raso, mascarando um bloqueio
maior. São dois defeitos:

  1. BUFFERS NÃO-PERSISTENTES COM LIXO. O `from_pretrained` do transformers 5.x
     inicializa em *meta device* e materializa a partir do state_dict. Buffers
     registrados com `persistent=False` NÃO entram no state_dict — então nunca são
     materializados e ficam com memória não inicializada. O gte registra assim
     `position_ids` (o próprio código comenta "excluded when serialized") e, via
     `RotaryEmbedding`, `inv_freq`, `cos_cached` e `sin_cached`. Com lixo nesses
     valores, `position_ids` vira índice absurdo e estoura `IndexError` no RoPE.
     Correção: recomputar os quatro.

  2. `get_extended_attention_mask` FOI REMOVIDO. Era `ModuleUtilsMixin` no 4.x e
     não existe no 5.x; o `modeling.py` do gte o chama direto. Correção: repor a
     implementação padrão do 4.x.

O §33 concluiu "incompatibilidade estrutural" e arquivou o gte. A conclusão de que
ele não rodava estava certa; o diagnóstico, não. Nenhum dos dois defeitos é
estrutural — os dois são corrigíveis, e estão corrigidos aqui.
"""
from __future__ import annotations

from typing import Any


def _get_extended_attention_mask(
    self: Any, attention_mask: Any, input_shape: Any,
    device: Any = None, dtype: Any = None,
) -> Any:
    """Reposição do `ModuleUtilsMixin.get_extended_attention_mask` do transformers 4.x.

    O `modeling.py` do gte chama com só dois argumentos
    (`self.get_extended_attention_mask(attention_mask, input_shape)`), então os
    demais precisam ter default. O `dtype` sai de `self.dtype` em vez do argumento.
    """
    import torch

    if attention_mask.dim() == 3:
        extended = attention_mask[:, None, :, :]
    elif attention_mask.dim() == 2:
        extended = attention_mask[:, None, None, :]
    else:
        raise ValueError(
            f"Wrong shape for attention_mask (shape {tuple(attention_mask.shape)}, "
            f"must be 2 or 3D)"
        )
    extended = extended.to(dtype=self.dtype)
    return (1.0 - extended) * torch.finfo(self.dtype).min


def _reconstruir_buffers_nao_persistentes(modelo: Any) -> list[str]:
    """Recomputa buffers `persistent=False`, que o transformers 5.x deixa com lixo.

    Genérico e conservador: só mexe em buffer cujo nome ele sabe reconstruir.
    """
    import torch

    feito: list[str] = []

    for nome, mod in modelo.named_modules():
        nao_persistentes = getattr(mod, "_non_persistent_buffers_set", None)
        if not nao_persistentes:
            continue

        # position_ids: sempre 0..n-1
        if "position_ids" in nao_persistentes:
            buf = getattr(mod, "position_ids", None)
            if buf is not None and torch.is_tensor(buf):
                esperado = torch.arange(buf.numel(), dtype=torch.int64)
                if buf.dtype != torch.int64 or not torch.equal(buf, esperado):
                    mod.position_ids = esperado
                    feito.append(f"{nome}.position_ids")

        # RotaryEmbedding: inv_freq e derivados
        if "inv_freq" in nao_persistentes:
            dim = getattr(mod, "dim", None)
            base = getattr(mod, "base", None)
            if dim and base:
                inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
                mod.inv_freq = inv
                seq = getattr(mod, "max_seq_len_cached", None) \
                    or getattr(mod, "max_position_embeddings", None)
                if seq:
                    mod._set_cos_sin_cache(
                        seq_len=seq, device=inv.device, dtype=torch.float32
                    )
                feito.append(f"{nome}.rotary(inv_freq/cos/sin)")

    return feito


def consertar_gte(modelo: Any) -> list[str]:
    """Conserta, in-place, um modelo da arquitetura do gte. Devolve o que foi feito."""
    feito: list[str] = []

    # (2) get_extended_attention_mask
    classes = {type(m) for m in modelo.modules()}
    classes.add(type(modelo))
    for cls in classes:
        if not cls.__module__.startswith("transformers_modules"):
            continue
        if not hasattr(cls, "get_extended_attention_mask"):
            cls.get_extended_attention_mask = _get_extended_attention_mask
            feito.append(f"{cls.__name__}.get_extended_attention_mask")

    # (1) buffers
    feito += _reconstruir_buffers_nao_persistentes(modelo)

    return feito


def aplicar_shims() -> list[str]:
    """Aplica os shims necessários. Devolve o que foi aplicado (para log/diagnóstico)."""
    aplicados: list[str] = []

    try:
        import transformers.models.xlm_roberta.modeling_xlm_roberta as _xlm
    except ImportError:                       # transformers sem XLM-R: nada a fazer
        return aplicados

    nome = "create_position_ids_from_input_ids"
    if not hasattr(_xlm, nome) and hasattr(_xlm.XLMRobertaEmbeddings, nome):
        setattr(_xlm, nome, getattr(_xlm.XLMRobertaEmbeddings, nome))
        aplicados.append(f"xlm_roberta.{nome} (reposto a partir de XLMRobertaEmbeddings)")

    return aplicados
