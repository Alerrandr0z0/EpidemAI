"""Serviço offline: saída NLU não constitui autorização para executar SQL."""

import gc
import hashlib
import io
import logging
import math
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .contrato_nlu_unificado import AnotacaoNLU, EntradaNLU, decisoes_para_versao
from .decodificacao_nlu import (
    LimiaresNLU,
    PoliticaSeletivaNLU,
    aplicar_politica_seletiva,
    calcular_confianca_saidas,
)
from .inferencia_nlu import inferir_preparado
from .modelo_nlu import ModeloNLU
from .tokens_nlu import preparar_entrada


_LOGGER = logging.getLogger(__name__)


class _EncoderOpenVINO(nn.Module):
    """Adaptador fino de encoder OpenVINO CPU compatível com `ModeloNLU`."""

    def __init__(self, compiled_model) -> None:
        super().__init__()
        self._req = compiled_model.create_infer_request()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor]:
        saida = self._req.infer({
            "input_ids": input_ids.detach().cpu().numpy().astype(np.int64, copy=False),
            "attention_mask": attention_mask.detach().cpu().numpy().astype(np.int64, copy=False),
        })
        arr = next(iter(saida.values()))
        return (torch.from_numpy(arr),)


def _tentar_ativar_openvino(modelo: ModeloNLU, openvino_xml: Path | None) -> bool:
    """Substitui `modelo.encoder` por OpenVINO CPU se disponível; senão mantém PyTorch."""
    if openvino_xml is None or not Path(openvino_xml).is_file():
        return False
    try:
        import openvino as ov

        compiled = ov.Core().compile_model(str(openvino_xml), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
    except Exception as exc:
        _LOGGER.warning("Falha ao ativar encoder OpenVINO (%s); mantendo PyTorch: %s", openvino_xml, exc)
        return False
    modelo.encoder = _EncoderOpenVINO(compiled)
    gc.collect()
    return True


def carregar_pesos_verificados(checkpoint: Path, sha256: str) -> dict:
    """Verifica os mesmos bytes que serão desserializados, sem fallback pickle."""
    dados = Path(checkpoint).read_bytes()
    if hashlib.sha256(dados).hexdigest() != sha256:
        raise ValueError("SHA256 do checkpoint divergente")
    pesos = torch.load(io.BytesIO(dados), map_location="cpu", weights_only=True)
    if not isinstance(pesos, dict) or not isinstance(pesos.get("modelo"), dict):
        raise ValueError("checkpoint inválido: dicionário de pesos ausente")
    return pesos


def validar_config_contrato(config: dict, estado: dict, revisao: str) -> str:
    """Rejeita metadados ou cabeça incompatíveis antes de carregar o encoder."""
    versao = config.get("versao_contrato", "1.0.0")
    classes = decisoes_para_versao(versao)
    if versao == "2.0.0" and "classes_decisao" not in config:
        raise ValueError("K5 exige classes_decisao explícitas e ordenadas")
    if "classes_decisao" in config and tuple(config["classes_decisao"]) != classes:
        raise ValueError("classes_decisao incompatíveis ou fora de ordem")
    if "revisao" in config and config["revisao"] != revisao:
        raise ValueError("revisão da configuração divergente")
    for chave, ndim in (("decisao.weight", 2), ("decisao.bias", 1)):
        tensor = estado.get(chave)
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != ndim or tensor.shape[0] != len(classes):
            raise ValueError(f"pesos {chave} incompatíveis com versão {versao}")
    return versao


def validar_metadata_checkpoint(pesos: dict, config: dict, revisao: str) -> str:
    """Compara só a semântica das colunas, não parâmetros de seleção/execução."""
    versao = validar_config_contrato(config, pesos["modelo"], revisao)
    embedded = pesos.get("config", {})
    if not isinstance(embedded, dict):
        raise ValueError("config do checkpoint deve ser dicionário")
    if versao == "2.0.0" and not all(
        chave in embedded for chave in ("versao_contrato", "classes_decisao")
    ):
        raise ValueError("checkpoint K5 exige versão e classes_decisao explícitas")
    if "versao_contrato" in embedded and embedded["versao_contrato"] != versao:
        raise ValueError("versão do checkpoint divergente")
    if "classes_decisao" in embedded and embedded["classes_decisao"] != list(
        decisoes_para_versao(versao)
    ) and embedded["classes_decisao"] != decisoes_para_versao(versao):
        raise ValueError("classes_decisao do checkpoint divergentes")
    if "revisao" in embedded and embedded["revisao"] != revisao:
        raise ValueError("revisão do checkpoint divergente")
    return versao


@dataclass(frozen=True)
class ResultadoNLU:
    anotacao: AnotacaoNLU
    confianca: float
    seletiva: dict


def _validar_parametros_servico(timeout: float, revisao: str, config: dict) -> None:
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout deve ser positivo e finito")
    if len(revisao) != 40 or any(c not in "0123456789abcdef" for c in revisao):
        raise ValueError("revisão deve ser um commit fixo")
    for chave in ("limite", "orcamento_tokens"):
        if type(config.get(chave)) is not int or config[chave] <= 0:
            raise ValueError(f"{chave} deve ser inteiro positivo")


def _detectar_flags_arquitetura(config: dict, estado: dict) -> tuple[bool, bool, bool]:
    v6 = bool(config.get("cabecas_v6", False)) or "emb_sem_gap" in estado
    v5 = bool(config.get("cabecas_v5", False)) or v6 or any(k.startswith("contexto_spans.") for k in estado)
    crf = bool(config["usar_crf"]) if "usar_crf" in config else any(k.startswith("crf_bio.") for k in estado)
    return v5, v6, crf


class ServicoNLU:
    def __init__(
        self, *, checkpoint: Path, base: str | Path, revisao: str,
        config: dict, sha256_checkpoint: str, cache: Path | None = None,
        timeout: float = 30.0,
        limiares: LimiaresNLU | None = None,
        politica: PoliticaSeletivaNLU | None = None,
        openvino_xml: Path | None = None,
    ):
        _validar_parametros_servico(timeout, revisao, config)
        pesos = carregar_pesos_verificados(checkpoint, sha256_checkpoint)
        versao_contrato = validar_metadata_checkpoint(pesos, config, revisao)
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
        v5, v6, crf = _detectar_flags_arquitetura(config, estado)
        self._modelo = ModeloNLU(
            encoder, dimensao=encoder.config.hidden_size,
            cabecas_v5=v5, cabecas_v6=v6, usar_crf=crf,
            versao_contrato=versao_contrato,
        )
        self._modelo.load_state_dict({
            k: v.float() if torch.is_floating_point(v) else v for k, v in estado.items()
        }, strict=True)
        self._modelo.eval()
        xml_cfg = config.get("openvino_encoder_xml")
        caminho_ov = openvino_xml or (Path(xml_cfg) if xml_cfg else None)
        self._openvino_ativo = _tentar_ativar_openvino(self._modelo, caminho_ov)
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
                        "decodificacao_dag", "decodificacao_global_dag",
                        "absorver_spans_ponte", "fallback_por_componente",
                    )},
                )
                modo_conf = self._config.get("modo_confianca_seletiva", "minimo")
                confianca = float(calcular_confianca_saidas(
                    saidas, spans, limiares=self._limiares, modo_confianca=modo_conf,
                )) if (
                    anotacao.esclarecimento is None and saidas is not None and spans
                ) else 0.0
                ajustada, seletiva = aplicar_politica_seletiva(
                    anotacao, confianca_cadeia=confianca, politica=self._politica,
                )
                return ResultadoNLU(ajustada, confianca, seletiva)
        finally:
            self._lock.release()
