"""Serviço offline NLU v8: OpenVINO NumPy em produção ou fallback PyTorch direto."""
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
from typing import Any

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
    calcular_distancia_mahalanobis,
    calcular_energia_decisoes,
    validar_temperatura_decisao,
)

_LOGGER = logging.getLogger(__name__)
preparar_entrada: Any = None
inferir_preparado: Any = None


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
        campos_validos = set(PoliticaSeletivaNLU.model_fields)
        dados = {k: v for k, v in emb_pol.items() if k in campos_validos}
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
    versao = config.get("versao_contrato", "2.0.0")
    classes = decisoes_para_versao(versao)
    if "classes_decisao" not in config:
        raise ValueError("K5 exige classes_decisao explícitas e ordenadas")
    if tuple(config["classes_decisao"]) != classes:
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
    if not all(chave in embedded for chave in ("versao_contrato", "classes_decisao")):
        raise ValueError("checkpoint K5 exige versão e classes_decisao explícitas")
    if embedded["versao_contrato"] != versao:
        raise ValueError("versão do checkpoint divergente")
    if list(embedded["classes_decisao"]) != list(decisoes_para_versao(versao)):
        raise ValueError("classes_decisao do checkpoint divergentes")
    if "revisao" in embedded and embedded["revisao"] != revisao:
        raise ValueError("revisão do checkpoint divergente")
    return versao


@dataclass(frozen=True)
class ResultadoNLU:
    anotacao: AnotacaoNLU
    confianca: float
    seletiva: dict


def _validar_numero_opcional(config: dict, chave: str, *, positivo: bool = False) -> None:
    if chave not in config or config[chave] is None:
        return
    val = config[chave]
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{chave} deve ser finito")
    if positivo and val <= 0.0:
        raise ValueError(f"{chave} deve ser finito e positivo")


def _validar_parametros_servico(timeout: float, revisao: str, config: dict) -> None:
    """Valida parâmetros vivos do serviço; tolera chaves extras de ``config_treino.json``."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout deve ser positivo e finito")
    if len(revisao) != 40 or any(c not in "0123456789abcdef" for c in revisao):
        raise ValueError("revisão deve ser um commit fixo")
    for chave in ("limite", "orcamento_tokens"):
        if type(config.get(chave)) is not int or config[chave] <= 0:
            raise ValueError(f"{chave} deve ser inteiro positivo")
    if "temperatura_decisao" in config:
        validar_temperatura_decisao(config["temperatura_decisao"])
    _validar_numero_opcional(config, "limiar_energia")
    _validar_numero_opcional(config, "logit_norm_tau", positivo=True)
    for chave_bool in ("aplicar_gate_energia", "quebrar_digitos_datas", "logit_norm_apenas_treino"):
        if chave_bool in config and not isinstance(config[chave_bool], bool):
            raise ValueError(f"{chave_bool} deve ser booleano")


def _mesclar_config_artefato(config: dict, pesos_meta: dict) -> dict:
    """Mescla metadados calibrados do artefato sem exigir duplicação em config externo."""
    cfg_ckpt = pesos_meta.get("config") if isinstance(pesos_meta.get("config"), dict) else {}
    res = dict(config)
    for chave in ("quebrar_digitos_datas", "logit_norm_apenas_treino"):
        if chave in cfg_ckpt:
            res[chave] = bool(cfg_ckpt[chave])
        elif chave not in res and chave in pesos_meta:
            res[chave] = bool(pesos_meta[chave])
    res["temperatura_decisao"] = validar_temperatura_decisao(
        config.get("temperatura_decisao", cfg_ckpt.get("temperatura_decisao", 1.0))
    )
    for fonte in (cfg_ckpt, pesos_meta):
        if "logit_norm_tau" not in res and fonte.get("logit_norm_tau") is not None:
            res["logit_norm_tau"] = float(fonte["logit_norm_tau"])
    if "modo_confianca_seletiva" not in res and isinstance(cfg_ckpt.get("modo_confianca_seletiva"), str):
        res["modo_confianca_seletiva"] = cfg_ckpt["modo_confianca_seletiva"]
    if "limiar_energia" not in res and "limiar_energia" in cfg_ckpt:
        res["limiar_energia"] = cfg_ckpt["limiar_energia"]
    if "aplicar_gate_energia" not in res and "aplicar_gate_energia" in cfg_ckpt:
        res["aplicar_gate_energia"] = bool(cfg_ckpt["aplicar_gate_energia"])
    return res


def _carregar_mahalanobis_ov(ov_dir: Path, meta: dict) -> dict[str, Any] | None:
    sha_esp = meta.get("mahalanobis_ood_sha256")
    nome_arq = meta.get("mahalanobis_ood_arquivo") or ("mahalanobis_ood.safetensors" if sha_esp else None)
    if not nome_arq:
        return None
    mah_path = ov_dir / str(nome_arq)
    if not mah_path.is_file():
        raise FileNotFoundError(f"mahalanobis_ood ausente: {mah_path}")
    if sha_esp and _sha256_arquivo(mah_path) != sha_esp:
        raise ValueError("mahalanobis_ood_sha256 divergente")
    from safetensors.numpy import load_file

    dados = load_file(str(mah_path))
    res: dict[str, Any] = {
        "medias": np.asarray(dados["medias"], dtype=np.float32),
        "precisao": np.asarray(dados["precisao"], dtype=np.float32),
    }
    if bool(meta.get("mahalanobis_ood_normalizar_l2", False)):
        res["normalizar_l2"] = True
    return res


def _carregar_mahalanobis_ckpt(pesos: dict) -> dict[str, Any] | None:
    raw = pesos.get("mahalanobis_ood")
    if not isinstance(raw, dict) or "medias" not in raw or "precisao" not in raw:
        return None
    res: dict[str, Any] = {
        k: v.detach().cpu().float().numpy() if hasattr(v, "detach") else np.asarray(v, dtype=np.float32)
        for k, v in (("medias", raw["medias"]), ("precisao", raw["precisao"]))
    }
    if bool(raw.get("normalizar_l2", False)):
        res["normalizar_l2"] = True
    return res


class ServicoNLU:
    def __init__(
        self,
        *,
        checkpoint: Path,
        base: str | Path,
        revisao: str,
        config: dict,
        sha256_checkpoint: str,
        cache: Path | None = None,
        timeout: float = 30.0,
        limiares: LimiaresNLU | None = None,
        politica: PoliticaSeletivaNLU | None = None,
        openvino_xml: Path | None = None,
    ):
        _validar_parametros_servico(timeout, revisao, config)
        self._motor_numpy: Any = None
        self._modelo: Any = None
        self._mahalanobis_ood: dict[str, Any] | None = None
        self._openvino_ativo = False

        xml_cfg = config.get("openvino_encoder_xml")
        caminho_ov = openvino_xml or (Path(xml_cfg) if xml_cfg else None)
        pesos_meta = self._tentar_carregar_numpy_openvino(
            checkpoint=checkpoint,
            revisao=revisao,
            config=config,
            sha256_checkpoint=sha256_checkpoint,
            caminho_ov=caminho_ov,
        )
        if pesos_meta is None:
            pesos_meta = self._carregar_pytorch(
                checkpoint=checkpoint,
                base=base,
                revisao=revisao,
                config=config,
                sha256_checkpoint=sha256_checkpoint,
                cache=cache,
            )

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
                _LOGGER.warning("checkpoint_sha256 divergente em %s; usando carga PyTorch.", meta_path)
                return None
            if _sha256_arquivo(heads_path) != meta.get("heads_sha256"):
                _LOGGER.warning("heads_sha256 divergente em %s; usando carga PyTorch.", heads_path)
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
            cfg_efetivo = _mesclar_config_artefato(config, meta)
            self._mahalanobis_ood = _carregar_mahalanobis_ov(ov_dir, meta)
            self._motor_numpy = MotorNLUNumPy(
                infer_request=compiled.create_infer_request(),
                tokenizer=tok,
                pesos_heads=estado_heads,
                id_inicio=int(especiais["inicio"]),
                id_fim=int(especiais["fim"]),
                id_pad=int(especiais["pad"]),
                versao_contrato=versao_contrato,
                logit_norm_tau=cfg_efetivo.get("logit_norm_tau"),
                logit_norm_apenas_treino=bool(cfg_efetivo.get("logit_norm_apenas_treino", False)),
                quebrar_digitos_datas=bool(cfg_efetivo.get("quebrar_digitos_datas", False)),
            )
            self._tokenizer = tok
            self._openvino_ativo = True
            liberar_memoria_arena()
            return meta
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("Carga NumPy NLU indisponível (%s); usando fallback PyTorch: %s", caminho_ov, exc)
            return None

    def _carregar_pytorch(
        self,
        *,
        checkpoint: Path,
        base: str | Path,
        revisao: str,
        config: dict,
        sha256_checkpoint: str,
        cache: Path | None,
    ) -> dict:
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        from .modelo_nlu import ModeloNLU

        pesos = carregar_pesos_verificados(checkpoint, sha256_checkpoint)
        versao_contrato = validar_metadata_checkpoint(pesos, config, revisao)
        offline: dict[str, Any] = {"local_files_only": True, "revision": revisao, "trust_remote_code": False}
        if cache is not None:
            offline["cache_dir"] = str(cache)
        encoder_config = AutoConfig.from_pretrained(base, **offline)
        encoder = AutoModel.from_config(encoder_config, trust_remote_code=False)
        self._tokenizer = AutoTokenizer.from_pretrained(base, use_fast=True, **offline)
        if not getattr(self._tokenizer, "is_fast", False):
            raise ValueError("tokenizer fast com offsets é obrigatório")

        cfg_efetivo = _mesclar_config_artefato(config, pesos)
        kwargs_mod: dict[str, Any] = {
            "dimensao": encoder.config.hidden_size,
            "versao_contrato": versao_contrato,
        }
        if cfg_efetivo.get("logit_norm_tau") is not None:
            kwargs_mod["logit_norm_tau"] = float(cfg_efetivo["logit_norm_tau"])
        if cfg_efetivo.get("logit_norm_apenas_treino") is not None:
            kwargs_mod["logit_norm_apenas_treino"] = bool(cfg_efetivo["logit_norm_apenas_treino"])

        self._modelo = ModeloNLU(encoder, **kwargs_mod)
        self._modelo.load_state_dict(
            {k: v.float() if torch.is_floating_point(v) else v for k, v in pesos["modelo"].items()},
            strict=True,
        )
        self._modelo.eval()
        self._mahalanobis_ood = _carregar_mahalanobis_ckpt(pesos)
        return pesos

    def _executar_inferencia(
        self,
        entrada: EntradaNLU,
        *,
        config: dict,
        data_ref: str,
        temp_dec: float,
        incluir_emb_pergunta: bool,
    ):
        extra_emb = {"incluir_embedding_pergunta": True} if incluir_emb_pergunta else {}
        if getattr(self, "_motor_numpy", None) is not None:
            return self._motor_numpy.inferir(
                entrada,
                self._limiares,
                limite=config["limite"],
                orcamento_tokens=config["orcamento_tokens"],
                data_referencia=data_ref,
                temperatura_decisao=temp_dec,
                **extra_emb,
            )

        import torch

        fn_prep = preparar_entrada
        if fn_prep is None:
            from .tokens_nlu import preparar_entrada as fn_prep
        fn_inf = inferir_preparado
        if fn_inf is None:
            from .inferencia_nlu import inferir_preparado as fn_inf
        extra_tok = {"quebrar_digitos_datas": True} if bool(config.get("quebrar_digitos_datas", False)) else {}
        with torch.inference_mode():
            tokens = fn_prep(
                entrada,
                self._tokenizer,
                limite=config["limite"],
                orcamento_tokens=config["orcamento_tokens"],
                data_referencia=data_ref,
                **extra_tok,
            )
            return fn_inf(
                self._modelo,
                entrada,
                tokens,
                self._limiares,
                temperatura_decisao=temp_dec,
                **extra_emb,
            )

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
        mah_ood = getattr(self, "_mahalanobis_ood", None)
        if not self._lock.acquire(timeout=self._timeout):
            raise TimeoutError("inferência NLU ocupada")
        try:
            anotacao, saidas, spans = self._executar_inferencia(
                entrada,
                config=config,
                data_ref=data_ref,
                temp_dec=temp_dec,
                incluir_emb_pergunta=mah_ood is not None,
            )
            modo_conf = config.get("modo_confianca_seletiva", "minimo")
            pronta = anotacao.esclarecimento is None and saidas is not None and bool(spans)
            confianca = (
                float(
                    calcular_confianca_saidas(
                        saidas,
                        spans,
                        limiares=self._limiares,
                        modo_confianca=modo_conf,
                        temperatura_decisao=temp_dec,
                    )
                )
                if pronta
                else 0.0
            )
            energia_max = (
                calcular_energia_decisoes(saidas, spans, temperatura_decisao=temp_dec)
                if pronta
                else None
            )
            emb_q = saidas.get("embedding_pergunta") if isinstance(saidas, dict) else None
            distancia_mahalanobis = (
                calcular_distancia_mahalanobis(emb_q, mah_ood) if mah_ood is not None else None
            )
            gate_energia = bool(config.get("aplicar_gate_energia", self._politica.aplicar_gate_energia))
            ajustada, seletiva = aplicar_politica_seletiva(
                anotacao,
                confianca_cadeia=confianca,
                politica=self._politica,
                energia_max=energia_max,
                limiar_energia=config.get("limiar_energia"),
                aplicar_gate_energia=gate_energia,
                distancia_mahalanobis=distancia_mahalanobis,
            )
            return ResultadoNLU(ajustada, confianca, seletiva)
        finally:
            self._lock.release()
