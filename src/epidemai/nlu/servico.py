"""Serviço offline: saída NLU não constitui autorização para executar SQL."""

from dataclasses import dataclass
import hashlib
import io
import math
from pathlib import Path
import threading

import torch

from .contrato_nlu_unificado import AnotacaoNLU, EntradaNLU
from .decodificacao_nlu import (
    LimiaresNLU, PoliticaSeletivaNLU, aplicar_politica_seletiva,
    calcular_confianca_saidas,
)
from .inferencia_nlu import inferir_preparado
from .modelo_nlu import ModeloNLU
from .tokens_nlu import preparar_entrada


def carregar_pesos_verificados(checkpoint: Path, sha256: str) -> dict:
    """Verifica os mesmos bytes que serão desserializados, sem fallback pickle."""
    dados = Path(checkpoint).read_bytes()
    if hashlib.sha256(dados).hexdigest() != sha256:
        raise ValueError("SHA256 do checkpoint divergente")
    pesos = torch.load(io.BytesIO(dados), map_location="cpu", weights_only=True)
    if not isinstance(pesos, dict) or not isinstance(pesos.get("modelo"), dict):
        raise ValueError("checkpoint inválido: dicionário de pesos ausente")
    return pesos


@dataclass(frozen=True)
class ResultadoNLU:
    anotacao: AnotacaoNLU
    confianca: float
    seletiva: dict


class ServicoNLU:
    def __init__(
        self, *, checkpoint: Path, base: str | Path, revisao: str,
        config: dict, sha256_checkpoint: str, cache: Path | None = None,
        timeout: float = 30.0,
        limiares: LimiaresNLU | None = None,
        politica: PoliticaSeletivaNLU | None = None,
    ):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout deve ser positivo e finito")
        if len(revisao) != 40 or any(c not in "0123456789abcdef" for c in revisao):
            raise ValueError("revisão deve ser um commit fixo")
        for chave in ("limite", "orcamento_tokens"):
            if type(config.get(chave)) is not int or config[chave] <= 0:
                raise ValueError(f"{chave} deve ser inteiro positivo")
        pesos = carregar_pesos_verificados(checkpoint, sha256_checkpoint)
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        offline = dict(local_files_only=True, revision=revisao, trust_remote_code=False)
        if cache is not None:
            offline["cache_dir"] = str(cache)
        encoder_config = AutoConfig.from_pretrained(base, **offline)
        encoder = AutoModel.from_config(encoder_config, trust_remote_code=False)
        self._tokenizer = AutoTokenizer.from_pretrained(base, use_fast=True, **offline)
        if not getattr(self._tokenizer, "is_fast", False):
            raise ValueError("tokenizer fast com offsets é obrigatório")
        estado = pesos["modelo"]
        v6 = bool(config.get("cabecas_v6", False)) or "emb_sem_gap" in estado
        v5 = bool(config.get("cabecas_v5", False)) or v6 or any(k.startswith("contexto_spans.") for k in estado)
        crf = bool(config["usar_crf"]) if "usar_crf" in config else any(k.startswith("crf_bio.") for k in estado)
        self._modelo = ModeloNLU(
            encoder, dimensao=encoder.config.hidden_size,
            cabecas_v5=v5, cabecas_v6=v6, usar_crf=crf,
        )
        self._modelo.load_state_dict({
            k: v.float() if torch.is_floating_point(v) else v for k, v in estado.items()
        }, strict=True)
        self._modelo.eval()
        self._config = dict(config)
        self._limiares = limiares or LimiaresNLU(bio=.5, decisao=.5, dependencia=.5, margem_dependencia=.05)
        self._politica = politica or PoliticaSeletivaNLU(limiar_confianca=.75, max_componentes_aceitos=4, acao_fallback="clarificar")
        self._lock = threading.Lock()
        self._timeout = timeout

    def predizer(self, pergunta: str, historico: list[str]) -> ResultadoNLU:
        entrada = EntradaNLU(pergunta=pergunta, historico=historico)
        if not self._lock.acquire(timeout=self._timeout):
            raise TimeoutError("inferência NLU ocupada")
        try:
            with torch.inference_mode():
                tokens = preparar_entrada(
                    entrada, self._tokenizer, limite=self._config["limite"],
                    orcamento_tokens=self._config["orcamento_tokens"],
                )
                anotacao, saidas, spans = inferir_preparado(
                    self._modelo, entrada, tokens, self._limiares,
                    **{k: bool(self._config.get(k, False)) for k in (
                        "decodificacao_dag", "absorver_spans_ponte", "fallback_por_componente"
                    )},
                )
                confianca = float(calcular_confianca_saidas(saidas, spans)) if (
                    anotacao.esclarecimento is None and saidas is not None and spans
                ) else 0.0
                ajustada, seletiva = aplicar_politica_seletiva(
                    anotacao, confianca_cadeia=confianca, politica=self._politica,
                )
                return ResultadoNLU(ajustada, confianca, seletiva)
        finally:
            self._lock.release()
