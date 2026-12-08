"""Serviço offline: saída NLU não constitui autorização para executar SQL."""
from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import threading
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.openvino_runtime import liberar_memoria_arena, obter_core_openvino

from .contrato_nlu_unificado import (
    AnotacaoNLU,
    EntradaNLU,
    decisoes_para_versao,
    validar_data_referencia,
)
from .decodificacao_nlu import (
    LimiaresNLU,
    PoliticaSeletivaNLU,
    aplicar_politica_seletiva,
    calcular_confianca_saidas,
    calcular_energia_decisoes,
    validar_temperatura_decisao,
)

if TYPE_CHECKING:
    from .modelo_nlu import ModeloNLU


_LOGGER = logging.getLogger(__name__)
preparar_entrada: Any = None
inferir_preparado: Any = None


class _EncoderOpenVINO:
    """Adaptador fino de encoder OpenVINO CPU compatível com `ModeloNLU`."""

    def __init__(self, compiled_model) -> None:
        self._req = compiled_model.create_infer_request()

    def __call__(self, input_ids: Any, attention_mask: Any) -> tuple[Any]:
        import torch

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
        compiled = obter_core_openvino().compile_model(
            str(openvino_xml), "CPU", {"PERFORMANCE_HINT": "LATENCY"}
        )
    except Exception as exc:
        _LOGGER.warning("Falha ao ativar encoder OpenVINO (%s); mantendo PyTorch: %s", openvino_xml, exc)
        return False
    modelo.encoder = _EncoderOpenVINO(compiled)
    liberar_memoria_arena()
    return True


def _sha256_arquivo(caminho: Path) -> str:
    with Path(caminho).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _resolver_limiares(limiares: LimiaresNLU | None, pesos_meta: dict) -> LimiaresNLU:
    if limiares is not None:
        return limiares
    emb_lim = pesos_meta.get("limiares")
    if isinstance(emb_lim, dict):
        return LimiaresNLU(**emb_lim)
    return LimiaresNLU(bio=.5, decisao=.5, dependencia=.5, margem_dependencia=.05)


def _resolver_politica(politica: PoliticaSeletivaNLU | None, pesos_meta: dict) -> PoliticaSeletivaNLU:
    if politica is not None:
        return politica
    emb_pol = pesos_meta.get("politica_seletiva")
    if isinstance(emb_pol, dict):
        dados = dict(emb_pol)
        eng_cal = pesos_meta.get("energia_p95_cal")
        if (
            "limiar_energia" not in dados
            and eng_cal is not None
            and not isinstance(eng_cal, bool)
            and isinstance(eng_cal, (int, float))
            and math.isfinite(eng_cal)
        ):
            dados["limiar_energia"] = float(eng_cal)
        return PoliticaSeletivaNLU(**dados)
    return PoliticaSeletivaNLU(limiar_confianca=.75, max_componentes_aceitos=4, acao_fallback="clarificar")


def carregar_pesos_verificados(checkpoint: Path, sha256: str) -> dict:
    """Verifica os mesmos bytes que serão desserializados, sem fallback pickle."""
    import torch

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
        if not (hasattr(tensor, "ndim") and hasattr(tensor, "shape")) or tensor.ndim != ndim or tensor.shape[0] != len(classes):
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
    if "temperatura_decisao" in config:
        validar_temperatura_decisao(config["temperatura_decisao"])
    if "limiar_energia" in config and config["limiar_energia"] is not None:
        val_eng = config["limiar_energia"]
        if isinstance(val_eng, bool) or not isinstance(val_eng, (int, float)) or not math.isfinite(val_eng):
            raise ValueError("limiar_energia deve ser finito")
    if "aplicar_gate_energia" in config and not isinstance(config["aplicar_gate_energia"], bool):
        raise ValueError("aplicar_gate_energia deve ser booleano")


def _mesclar_config_artefato(config: dict, pesos_meta: dict) -> dict:
    """Mescla metadados calibrados do artefato sem exigir duplicação em config externo."""
    cfg_ckpt = pesos_meta.get("config") if isinstance(pesos_meta.get("config"), dict) else {}
    res = dict(config)
    for chave in (
        "fallback_por_componente",
        "decodificacao_dag",
        "decodificacao_global_dag",
        "absorver_spans_ponte",
    ):
        if chave in cfg_ckpt:
            res[chave] = bool(cfg_ckpt[chave])
    if "temperatura_decisao" in config:
        res["temperatura_decisao"] = validar_temperatura_decisao(config["temperatura_decisao"])
    elif "temperatura_decisao" in cfg_ckpt:
        res["temperatura_decisao"] = validar_temperatura_decisao(cfg_ckpt["temperatura_decisao"])
    else:
        res["temperatura_decisao"] = 1.0
    if "limiar_energia" not in res and "limiar_energia" in cfg_ckpt:
        res["limiar_energia"] = cfg_ckpt["limiar_energia"]
    if "aplicar_gate_energia" not in res and "aplicar_gate_energia" in cfg_ckpt:
        res["aplicar_gate_energia"] = bool(cfg_ckpt["aplicar_gate_energia"])
    return res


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
        self._motor_numpy: Any = None

        xml_cfg = config.get("openvino_encoder_xml")
        caminho_ov = openvino_xml or (Path(xml_cfg) if xml_cfg else None)
        carregado_numpy = self._tentar_carregar_numpy_openvino(
            checkpoint=checkpoint,
            revisao=revisao,
            config=config,
            sha256_checkpoint=sha256_checkpoint,
            caminho_ov=caminho_ov,
        )
        if carregado_numpy is not None:
            pesos_meta = carregado_numpy
        else:
            from transformers import AutoConfig, AutoModel, AutoTokenizer

            offline = dict(local_files_only=True, revision=revisao, trust_remote_code=False)
            if cache is not None:
                offline["cache_dir"] = str(cache)

            carregado_leve = self._tentar_carregar_heads_openvino(
                checkpoint=checkpoint,
                base=base,
                revisao=revisao,
                config=config,
                sha256_checkpoint=sha256_checkpoint,
                offline=offline,
                caminho_ov=caminho_ov,
            )
            if carregado_leve is not None:
                pesos_meta = carregado_leve
            else:
                import torch
                from .modelo_nlu import ModeloNLU

                pesos = carregar_pesos_verificados(checkpoint, sha256_checkpoint)
                validar_metadata_checkpoint(pesos, config, revisao)
                encoder_config = AutoConfig.from_pretrained(base, **offline)
                encoder = AutoModel.from_config(encoder_config, trust_remote_code=False)
                self._tokenizer = AutoTokenizer.from_pretrained(base, use_fast=True, **offline)
                if not getattr(self._tokenizer, "is_fast", False):
                    raise ValueError("tokenizer fast com offsets é obrigatório")
                estado = pesos["modelo"]
                v5, v6, crf = _detectar_flags_arquitetura(config, estado)
                versao_contrato = validar_metadata_checkpoint(pesos, config, revisao)
                self._modelo = ModeloNLU(
                    encoder, dimensao=encoder.config.hidden_size,
                    cabecas_v5=v5, cabecas_v6=v6, usar_crf=crf,
                    versao_contrato=versao_contrato,
                )
                self._modelo.load_state_dict({
                    k: v.float() if torch.is_floating_point(v) else v for k, v in estado.items()
                }, strict=True)
                self._modelo.eval()
                self._openvino_ativo = _tentar_ativar_openvino(self._modelo, caminho_ov)
                pesos_meta = pesos

        self._config = _mesclar_config_artefato(config, pesos_meta)
        self._limiares = _resolver_limiares(limiares, pesos_meta)
        self._politica = _resolver_politica(politica, pesos_meta)
        self._lock = threading.Lock()
        self._timeout = timeout

    def _tentar_carregar_numpy_openvino(
        self,
        *,
        checkpoint: Path,
        revisao: str,
        config: dict,
        sha256_checkpoint: str,
        caminho_ov: Path | None,
    ) -> dict | None:
        if caminho_ov is None or not Path(caminho_ov).is_file():
            return None
        ov_dir = Path(caminho_ov).parent
        heads_path = ov_dir / "norberto_heads.safetensors"
        meta_path = ov_dir / "norberto_meta.json"
        tok_path = ov_dir / "tokenizer.json"
        if not (heads_path.is_file() and meta_path.is_file() and tok_path.is_file()):
            return None

        if _sha256_arquivo(checkpoint) != sha256_checkpoint:
            raise ValueError("SHA256 do checkpoint divergente")

        try:
            from safetensors.numpy import load_file
            from tokenizers import Tokenizer

            from .runtime_numpy import MotorNLUNumPy

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("checkpoint_sha256") != sha256_checkpoint:
                _LOGGER.warning("checkpoint_sha256 divergente em %s; usando carga completa.", meta_path)
                return None
            if _sha256_arquivo(heads_path) != meta.get("heads_sha256"):
                _LOGGER.warning("heads_sha256 divergente em %s; usando carga completa.", heads_path)
                return None
            especiais = meta.get("token_especiais")
            if not isinstance(especiais, dict) or not all(k in especiais for k in ("inicio", "fim", "pad")):
                return None

            estado_heads = load_file(str(heads_path))
            versao_contrato = validar_metadata_checkpoint(
                {"modelo": estado_heads, "config": meta.get("config", {})},
                config,
                revisao,
            )
            tok = Tokenizer.from_file(str(tok_path))
            compiled = obter_core_openvino().compile_model(
                str(caminho_ov), "CPU", {"PERFORMANCE_HINT": "LATENCY"}
            )
            v5, v6, crf = _detectar_flags_arquitetura(config, estado_heads)
            self._motor_numpy = MotorNLUNumPy(
                infer_request=compiled.create_infer_request(),
                tokenizer=tok,
                pesos_heads=estado_heads,
                id_inicio=int(especiais["inicio"]),
                id_fim=int(especiais["fim"]),
                id_pad=int(especiais["pad"]),
                cabecas_v5=v5,
                cabecas_v6=v6,
                usar_crf=crf,
                versao_contrato=versao_contrato,
            )
            self._modelo = None
            self._tokenizer = tok
            self._openvino_ativo = True
            liberar_memoria_arena()
            return meta
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("Carga NumPy NLU indisponível (%s); tentando fallback: %s", caminho_ov, exc)
            return None

    def _tentar_carregar_heads_openvino(
        self,
        *,
        checkpoint: Path,
        base: str | Path,
        revisao: str,
        config: dict,
        sha256_checkpoint: str,
        offline: dict,
        caminho_ov: Path | None,
    ) -> dict | None:
        if caminho_ov is None or not Path(caminho_ov).is_file():
            return None
        ov_dir = Path(caminho_ov).parent
        heads_path = ov_dir / "norberto_heads.safetensors"
        meta_path = ov_dir / "norberto_meta.json"
        if not (heads_path.is_file() and meta_path.is_file()):
            return None

        if _sha256_arquivo(checkpoint) != sha256_checkpoint:
            raise ValueError("SHA256 do checkpoint divergente")

        try:
            from safetensors.torch import load_file
            import torch
            from transformers import AutoTokenizer

            from .modelo_nlu import ModeloNLU

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("checkpoint_sha256") != sha256_checkpoint:
                _LOGGER.warning("checkpoint_sha256 divergente em %s; usando carga completa.", meta_path)
                return None
            if _sha256_arquivo(heads_path) != meta.get("heads_sha256"):
                _LOGGER.warning("heads_sha256 divergente em %s; usando carga completa.", heads_path)
                return None

            estado_heads = load_file(str(heads_path))
            versao_contrato = validar_metadata_checkpoint(
                {"modelo": estado_heads, "config": meta.get("config", {})},
                config,
                revisao,
            )
            tok = AutoTokenizer.from_pretrained(base, use_fast=True, **offline)
            if not getattr(tok, "is_fast", False):
                raise ValueError("tokenizer fast com offsets é obrigatório")

            compiled = obter_core_openvino().compile_model(
                str(caminho_ov), "CPU", {"PERFORMANCE_HINT": "LATENCY"}
            )
            v5, v6, crf = _detectar_flags_arquitetura(config, estado_heads)
            modelo = ModeloNLU(
                _EncoderOpenVINO(compiled),
                dimensao=int(meta["hidden_size"]),
                cabecas_v5=v5,
                cabecas_v6=v6,
                usar_crf=crf,
                versao_contrato=versao_contrato,
            )
            missing, _ = modelo.load_state_dict(
                {k: v.float() if torch.is_floating_point(v) else v for k, v in estado_heads.items()},
                strict=False,
            )
            faltantes_heads = [k for k in missing if not k.startswith("encoder.")]
            if faltantes_heads:
                raise RuntimeError(f"pesos de cabeça ausentes: {faltantes_heads[:5]}")
            modelo.eval()
            self._tokenizer = tok
            self._modelo = modelo
            self._openvino_ativo = True
            liberar_memoria_arena()
            return meta
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("Carga heads-only NLU indisponível (%s); usando fallback completo: %s", caminho_ov, exc)
            return None

    def predizer(
        self,
        pergunta: str,
        historico: list[str],
        *,
        data_referencia: str | None = None,
    ) -> ResultadoNLU:
        entrada = EntradaNLU(pergunta=pergunta, historico=historico)
        config = getattr(self, "_config", {})
        data_ref = (
            validar_data_referencia(data_referencia)
            if data_referencia is not None
            else date.today().isoformat()
        )
        temp_dec = float(config.get("temperatura_decisao", 1.0))
        if not self._lock.acquire(timeout=self._timeout):
            raise TimeoutError("inferência NLU ocupada")
        try:
            if getattr(self, "_motor_numpy", None) is not None:
                anotacao, saidas, spans = self._motor_numpy.inferir(
                    entrada,
                    self._limiares,
                    limite=config["limite"],
                    orcamento_tokens=config["orcamento_tokens"],
                    data_referencia=data_ref,
                    temperatura_decisao=temp_dec,
                    **{k: bool(config.get(k, False)) for k in (
                        "decodificacao_dag", "decodificacao_global_dag",
                        "absorver_spans_ponte", "fallback_por_componente",
                    )},
                )
            else:
                import torch

                fn_prep = preparar_entrada
                if fn_prep is None:
                    from .tokens_nlu import preparar_entrada as fn_prep
                fn_inf = inferir_preparado
                if fn_inf is None:
                    from .inferencia_nlu import inferir_preparado as fn_inf

                with torch.inference_mode():
                    tokens = fn_prep(
                        entrada, self._tokenizer, limite=config["limite"],
                        orcamento_tokens=config["orcamento_tokens"],
                        data_referencia=data_ref,
                    )
                    anotacao, saidas, spans = fn_inf(
                        self._modelo, entrada, tokens, self._limiares,
                        temperatura_decisao=temp_dec,
                        **{k: bool(config.get(k, False)) for k in (
                            "decodificacao_dag", "decodificacao_global_dag",
                            "absorver_spans_ponte", "fallback_por_componente",
                        )},
                    )
            modo_conf = config.get("modo_confianca_seletiva", "minimo")
            pronta = anotacao.esclarecimento is None and saidas is not None and bool(spans)
            confianca = float(calcular_confianca_saidas(
                saidas,
                spans,
                limiares=self._limiares,
                modo_confianca=modo_conf,
                temperatura_decisao=temp_dec,
            )) if pronta else 0.0
            energia_max = (
                calcular_energia_decisoes(saidas, spans, temperatura_decisao=temp_dec)
                if pronta
                else None
            )
            gate_energia = (
                bool(config["aplicar_gate_energia"])
                if "aplicar_gate_energia" in config
                else bool(self._politica.aplicar_gate_energia)
            )
            ajustada, seletiva = aplicar_politica_seletiva(
                anotacao,
                confianca_cadeia=confianca,
                politica=self._politica,
                energia_max=energia_max,
                limiar_energia=config.get("limiar_energia"),
                aplicar_gate_energia=gate_energia,
            )
            return ResultadoNLU(ajustada, confianca, seletiva)
        finally:
            self._lock.release()
