"""CLI experimental de treino conjunto, com preflight antes de carregar pesos.

Não autoriza treino por si: exige ``--autorizacao-treino SIM`` e manifestos
de treino/desenvolvimento sem qualquer entrada confirmatória.
"""

from __future__ import annotations

import argparse
import contextlib
import faulthandler
import gc
import hashlib
import io
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, decisoes_para_versao, validar_data_referencia
from epidemai.nlu.decodificacao_nlu import LimiaresNLU, validar_temperatura_decisao
from .reserva_nlu import verificar_manifesto
from .treino_nlu import validar_pesos_perda

PAPEIS = ("treino", "desenvolvimento", "confirmatorio")

CAMPOS_CONFIG_OBRIGATORIOS = frozenset({
    "modelo", "revisao", "epocas", "taxa", "acumulacao",
    "limite", "orcamento_tokens", "semente", "candidatos_limiares",
})
CAMPOS_CONFIG_OPCIONAIS = frozenset({
    "taxa_cabecas", "weight_decay", "jitter_spans", "pesos_perda",
    "pesos_classes_bio", "pesos_classes_decisao",
    "label_smoothing_decisao", "label_smoothing_dependencia",
    "pos_weight_dependencia", "clip_grad_norm", "warmup_proporcao",
    "decaimento_cosseno", "cabecas_v5", "cabecas_v6", "cabecas_v7",
    "quebrar_digitos_datas", "logit_norm_tau", "focal_gamma_dep",
    "focal_alpha_dep", "vrex_beta", "peso_relacao_temporal",
    "group_dro_eta", "amostragem_grupo_alpha", "dfr_epocas", "dfr_l2",
    "rdrop_alpha", "supcon_alpha", "supcon_temperatura",
    "logit_norm_apenas_treino", "usar_mahalanobis_ood",
    "mahalanobis_incluir_ascii", "mahalanobis_shrinkage", "mahalanobis_subcentroides",
    "mahalanobis_normalizar_l2", "p_gap_dropout",
    "knn_bank_tamanho", "knn_k", "usar_crf",
    "decodificacao_dag", "decodificacao_global_dag",
    "modo_confianca_seletiva", "absorver_spans_ponte",
    "fallback_por_componente", "p_spans_previstos",
    "epoca_inicio_spans_previstos", "paciencia_epocas",
    "encoder_dropout", "tamanho_lote", "amp",
    "versao_contrato", "classes_decisao",
    "calibracao_seletiva", "revisao_tokenizer",
    "usar_data_referencia", "temperatura_decisao",
    "calibrar_temperatura", "limiar_energia",
})


def _texto(valor) -> bool:
    return isinstance(valor, str) and bool(valor.strip())


def _numero_finito(valor) -> bool:
    return not isinstance(valor, bool) and isinstance(valor, (int, float)) and math.isfinite(valor)


def _validar_campos_basicos_config(config: dict) -> None:
    if not isinstance(config, dict):
        raise ValueError("configuração deve ser objeto")
    for campo in ("modelo", "revisao"):
        if not _texto(config.get(campo)):
            raise ValueError(f"configuração sem {campo}")
    for campo, minimo in (("epocas", 1), ("acumulacao", 1), ("tamanho_lote", 1), ("limite", 3), ("orcamento_tokens", 1), ("semente", 0)):
        if campo == "tamanho_lote" and campo not in config:
            continue
        valor = config.get(campo)
        if isinstance(valor, bool) or not isinstance(valor, int) or valor < minimo:
            raise ValueError(f"configuração inválida em {campo}")
    taxa = config.get("taxa")
    if not _numero_finito(taxa) or taxa <= 0:
        raise ValueError("configuração inválida em taxa")


def _validar_faixas_numericas_config(config: dict) -> None:
    faixas = (
        ("taxa_cabecas", 0.0, False, None, True),
        ("weight_decay", 0.0, True, None, True),
        ("jitter_spans", 0.0, True, 1.0, False),
        ("label_smoothing_decisao", 0.0, True, 1.0, False),
        ("label_smoothing_dependencia", 0.0, True, 1.0, False),
        ("pos_weight_dependencia", 0.0, False, None, True),
        ("clip_grad_norm", 0.0, False, None, True),
        ("warmup_proporcao", 0.0, True, 0.5, True),
        ("p_spans_previstos", 0.0, True, 1.0, True),
        ("p_gap_dropout", 0.0, True, 0.8, True),
        ("encoder_dropout", 0.0, True, 0.5, True),
        ("logit_norm_tau", 0.0, False, None, True),
        ("focal_gamma_dep", 0.0, True, None, True),
        ("focal_alpha_dep", 0.0, False, 1.0, False),
        ("vrex_beta", 0.0, True, None, True),
        ("peso_relacao_temporal", 0.0, True, None, True),
        ("group_dro_eta", 0.0, True, None, True),
        ("amostragem_grupo_alpha", 0.0, False, 1.0, True),
        ("dfr_l2", 0.0, True, None, True),
        ("mahalanobis_shrinkage", 0.0, False, 1.0, False),
        ("rdrop_alpha", 0.0, True, None, True),
        ("supcon_alpha", 0.0, True, None, True),
        ("supcon_temperatura", 0.0, False, None, True),
    )
    for campo, inf, inc_inf, sup, inc_sup in faixas:
        if campo not in config or (
            config[campo] is None
            and campo in ("logit_norm_tau", "focal_gamma_dep", "focal_alpha_dep", "amostragem_grupo_alpha")
        ):
            continue
        val = config[campo]
        if not _numero_finito(val):
            raise ValueError(f"configuração inválida em {campo}")
        acima = val >= inf if inc_inf else val > inf
        abaixo = True if sup is None else (val <= sup if inc_sup else val < sup)
        if not (acima and abaixo):
            raise ValueError(f"configuração inválida em {campo}")


def _validar_pesos_e_flags_config(config: dict) -> None:
    classes = decisoes_para_versao(config.get("versao_contrato", "1.0.0"))
    if config.get("versao_contrato", "1.0.0") == "2.0.0" and "classes_decisao" not in config:
        raise ValueError("K5 exige classes_decisao canônicas")
    if "classes_decisao" in config and tuple(config["classes_decisao"]) != classes:
        raise ValueError("classes_decisao devem seguir a ordem canônica do contrato")
    if "pesos_perda" in config:
        try:
            validar_pesos_perda(config["pesos_perda"], exigir_nao_vazio=True)
        except ValueError as exc:
            raise ValueError("configuração inválida em pesos_perda") from exc
    for campo, esperado in (("pesos_classes_bio", 3), ("pesos_classes_decisao", len(classes))):
        if campo not in config:
            continue
        valores = config[campo]
        if (
            not isinstance(valores, (list, tuple))
            or len(valores) != esperado
            or any(not _numero_finito(v) or v <= 0 for v in valores)
        ):
            raise ValueError(f"configuração inválida em {campo}")
    for campo_bool in (
        "decaimento_cosseno",
        "cabecas_v5",
        "cabecas_v6",
        "cabecas_v7",
        "quebrar_digitos_datas",
        "usar_crf",
        "decodificacao_dag",
        "decodificacao_global_dag",
        "absorver_spans_ponte",
        "fallback_por_componente",
        "amp",
        "usar_data_referencia",
        "calibrar_temperatura",
        "logit_norm_apenas_treino",
        "usar_mahalanobis_ood",
        "mahalanobis_incluir_ascii",
        "mahalanobis_normalizar_l2",
    ):
        if campo_bool in config and not isinstance(config[campo_bool], bool):
            raise ValueError(f"configuração inválida em {campo_bool}")
    if "temperatura_decisao" in config:
        validar_temperatura_decisao(config["temperatura_decisao"])
    if "limiar_energia" in config and config["limiar_energia"] is not None and not _numero_finito(config["limiar_energia"]):
        raise ValueError("configuração inválida em limiar_energia")
    if "modo_confianca_seletiva" in config and config["modo_confianca_seletiva"] not in (
        "minimo",
        "margem_dag",
        "margem_decisao",
    ):
        raise ValueError("configuração inválida em modo_confianca_seletiva")
    for campo_int in ("epoca_inicio_spans_previstos", "paciencia_epocas", "knn_k"):
        if campo_int in config:
            valor = config[campo_int]
            if isinstance(valor, bool) or not isinstance(valor, int) or valor < 1:
                raise ValueError(f"configuração inválida em {campo_int}")
    if "mahalanobis_subcentroides" in config and config["mahalanobis_subcentroides"] is not None:
        sub = config["mahalanobis_subcentroides"]
        if (
            not isinstance(sub, dict)
            or any(
                not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, int) or v < 1
                for k, v in sub.items()
            )
        ):
            raise ValueError("configuração inválida em mahalanobis_subcentroides")
    if "dfr_epocas" in config:
        valor = config["dfr_epocas"]
        if isinstance(valor, bool) or not isinstance(valor, int) or valor < 0:
            raise ValueError("configuração inválida em dfr_epocas")
    if "knn_bank_tamanho" in config:
        valor = config["knn_bank_tamanho"]
        if isinstance(valor, bool) or not isinstance(valor, int) or valor < 0:
            raise ValueError("configuração inválida em knn_bank_tamanho")


def _validar_hiperparametros_nlu(config: dict) -> None:
    _validar_faixas_numericas_config(config)
    _validar_pesos_e_flags_config(config)


def _validar_candidatos_limiares(config: dict) -> None:
    candidatos = config.get("candidatos_limiares")
    if not isinstance(candidatos, list) or not candidatos:
        raise ValueError("configuração sem candidatos de limiares")
    try:
        [LimiaresNLU.model_validate(candidato) for candidato in candidatos]
    except Exception as exc:
        raise ValueError("candidato de limiar inválido") from exc


def validar_config(config: dict) -> None:
    """Valida campos obrigatórios, hiperparâmetros e candidatos de limiares."""
    _validar_campos_basicos_config(config)
    _validar_hiperparametros_nlu(config)
    _validar_candidatos_limiares(config)


def _ler_manifesto(caminho: Path, sha_esperado: str) -> dict:
    conteudo = Path(caminho).read_bytes()
    if not _texto(sha_esperado) or hashlib.sha256(conteudo).hexdigest() != sha_esperado:
        raise ValueError(f"manifesto com hash divergente: {caminho}")
    try:
        manifesto = json.loads(conteudo)
    except json.JSONDecodeError as exc:
        raise ValueError(f"manifesto inválido: {caminho}") from exc
    if not isinstance(manifesto, dict):
        raise ValueError("manifesto deve ser objeto")
    return manifesto


def _papeis(manifesto: dict) -> set[str]:
    arquivos = manifesto.get("arquivos")
    if not isinstance(arquivos, list):
        raise ValueError("manifesto sem lista de arquivos")
    return {entrada.get("papel") for entrada in arquivos if isinstance(entrada, dict)}


def _validar_separacao_manifestos(manifestos: dict[str, dict]) -> None:
    familias: dict[str, set[str]] = {p: set() for p in manifestos}
    ids: dict[str, set[str]] = {p: set() for p in manifestos}
    for papel, manifesto in manifestos.items():
        for entrada in manifesto["arquivos"]:
            familias[papel].update(entrada["familias"])
            ids[papel].update(entrada["ids"])
    from itertools import combinations
    for a, b in combinations(manifestos, 2):
        if familias[a] & familias[b]:
            raise ValueError(f"família cruza {a} e {b}")
        if ids[a] & ids[b]:
            raise ValueError(f"ID cruza {a} e {b}")


def _carregar_anotacoes_manifestos(caminhos: dict[str, list[Path]], manifestos: dict[str, dict]) -> dict[str, list]:
    anotacoes: dict[str, list] = {}
    for papel, manifesto in manifestos.items():
        registros = []
        for caminho, entrada in zip(caminhos[papel], manifesto["arquivos"], strict=True):
            conteudo = caminho.read_bytes()
            if hashlib.sha256(conteudo).hexdigest() != entrada["sha256"]:
                raise ValueError("dados alterados durante preflight")
            lote = [AnotacaoNLU.model_validate(json.loads(linha)) for linha in conteudo.splitlines() if linha.strip()]
            if (
                len({a.id for a in lote}) != len(lote)
                or {a.id for a in lote} != set(entrada["ids"])
                or {a.familia_id for a in lote} != set(entrada["familias"])
            ):
                raise ValueError("metadados do manifesto divergem do conteúdo")
            registros.extend(lote)
        anotacoes[papel] = registros
    return anotacoes


def preflight(args) -> dict:
    """Valida config, hashes, papéis e separação sem carregar modelo."""
    config_bytes = Path(args.config).read_bytes()
    config = json.loads(config_bytes)
    validar_config(config)

    manifestos = {
        "treino": _ler_manifesto(Path(args.manifesto_treino), args.sha256_manifesto_treino),
        "desenvolvimento": _ler_manifesto(Path(args.manifesto_dev), args.sha256_manifesto_dev),
    }
    manifesto_cal = getattr(args, "manifesto_dev_calibracao", None)
    if manifesto_cal:
        manifestos["dev_calibracao"] = _ler_manifesto(
            Path(manifesto_cal), getattr(args, "sha256_manifesto_dev_calibracao", None))
    elif config.get("versao_contrato", "1.0.0") == "2.0.0":
        raise ValueError("K5 exige manifesto dev_calibracao separado")
    for papel, manifesto in manifestos.items():
        if _papeis(manifesto) != {"desenvolvimento" if papel == "dev_calibracao" else papel}:
            raise ValueError(f"manifesto de {papel} contém papel incompatível")

    caminhos = {
        papel: verificar_manifesto(Path(args.base), manifesto,
                                  papel="desenvolvimento" if papel == "dev_calibracao" else papel)
        for papel, manifesto in manifestos.items()
    }
    _validar_separacao_manifestos(manifestos)
    # Usar snapshots dos mesmos bytes verificados, não reabrir dados após carregar o modelo.
    anotacoes = _carregar_anotacoes_manifestos(caminhos, manifestos)
    versao = config.get("versao_contrato", "1.0.0")
    if any(a.versao != versao for lote in anotacoes.values() for a in lote):
        raise ValueError("versão das anotações diverge de versao_contrato")

    retomar = bool(getattr(args, "retomar", False))
    saida = Path(args.saida)
    if saida.exists() and (not saida.is_dir() or (any(saida.iterdir()) and not retomar)):
        raise ValueError("diretório de saída deve estar vazio ou não existir")

    datas_ref_path = Path(args.base) / "datas_referencia_por_id.json"
    datas_referencia: dict[str, str] = {}
    if bool(config.get("usar_data_referencia", False)):
        if not datas_ref_path.is_file():
            raise ValueError("usar_data_referencia=True exige datas_referencia_por_id.json")
        bruto_datas = json.loads(datas_ref_path.read_text(encoding="utf-8"))
        if not isinstance(bruto_datas, dict):
            raise ValueError("datas_referencia_por_id.json deve ser objeto")
        datas_referencia = {
            str(k): str(validar_data_referencia(v))
            for k, v in bruto_datas.items()
            if v is not None
        }
        faltantes_dt = [
            a.id
            for papel in ("treino", "desenvolvimento", "dev_calibracao")
            for a in anotacoes.get(papel, [])
            if a.id not in datas_referencia
        ]
        if faltantes_dt:
            raise ValueError(
                f"usar_data_referencia=True: {len(faltantes_dt)} itens sem data_referencia "
                f"(ex.: {faltantes_dt[:5]})"
            )

    return {
        "preflight": bool(getattr(args, "preflight", False)),
        "autorizado": getattr(args, "autorizacao_treino", None) == "SIM",
        "retomar": retomar,
        "config": config,
        "saida": str(args.saida),
        "treino": [str(caminho) for caminho in caminhos["treino"]],
        "desenvolvimento": [str(caminho) for caminho in caminhos["desenvolvimento"]],
        "_anotacoes": anotacoes,
        "_datas_referencia": datas_referencia,
        "hashes": {
            "manifesto_treino": args.sha256_manifesto_treino,
            "manifesto_dev": args.sha256_manifesto_dev,
            "config": hashlib.sha256(config_bytes).hexdigest(),
            **({"manifesto_dev_calibracao": args.sha256_manifesto_dev_calibracao} if manifesto_cal else {}),
        },
        "autoriza_gpu": getattr(args, "autoriza_gpu", False) is True,
        "_timeout_segundos": _resolver_float_nao_negativo(
            getattr(args, "timeout_segundos", None), "NLU_TIMEOUT_SEGUNDOS", padrao=None,
        ),
        "_heartbeat_segundos": _resolver_float_nao_negativo(
            getattr(args, "heartbeat_segundos", None), "NLU_HEARTBEAT_SEGUNDOS", padrao=60.0,
        ),
        "_stall_dump_segundos": _resolver_float_nao_negativo(
            None, "NLU_STALL_DUMP_SEGUNDOS", padrao=300.0,
        ),
    }


def _resolver_float_nao_negativo(valor_arg, env_nome: str, *, padrao: float | None) -> float | None:
    bruto = valor_arg if valor_arg is not None else os.environ.get(env_nome)
    if bruto is None or (isinstance(bruto, str) and not bruto.strip()):
        return padrao
    if isinstance(bruto, bool):
        raise ValueError(f"valor booleano inválido para {env_nome}")
    try:
        valor = float(bruto)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"valor numérico inválido para {env_nome}: {bruto!r}") from exc
    if not math.isfinite(valor) or valor < 0:
        raise ValueError(f"valor deve ser finito e >= 0 para {env_nome}: {valor}")
    return valor


def _configurar_ambiente_seguro() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")


def _ativar_faulthandler() -> None:
    with contextlib.suppress(OSError, ValueError, AttributeError, io.UnsupportedOperation):
        if not faulthandler.is_enabled():
            faulthandler.enable(file=sys.stderr, all_threads=True)


def _log(mensagem: str) -> None:
    print(mensagem, file=sys.stderr, flush=True)


class _MonitorProgresso:
    """Emite heartbeat periódico em stderr e dump de threads se houver stall prolongado."""

    def __init__(self, *, heartbeat_segundos: float, stall_dump_segundos: float) -> None:
        self.heartbeat_segundos = float(heartbeat_segundos)
        self.stall_dump_segundos = float(stall_dump_segundos)
        self._inicio = time.monotonic()
        self._ultimo_pulso = self._inicio
        self._ultimo_dump_em = -1.0
        self._etapa = "inicializacao"
        self._lock = threading.Lock()
        self._parar = threading.Event()
        self._thread: threading.Thread | None = None

    def iniciar(self) -> None:
        if self.heartbeat_segundos <= 0:
            return
        self._thread = threading.Thread(target=self._loop, name="nlu-heartbeat", daemon=True)
        self._thread.start()

    def marcar(self, etapa: str) -> None:
        with self._lock:
            self._etapa = etapa
            self._ultimo_pulso = time.monotonic()
            self._ultimo_dump_em = -1.0

    def parar(self) -> None:
        self._parar.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._parar.wait(self.heartbeat_segundos):
            agora = time.monotonic()
            with self._lock:
                etapa = self._etapa
                idle = agora - self._ultimo_pulso
                total = agora - self._inicio
                deve_dumpar = (
                    self.stall_dump_segundos > 0
                    and idle >= self.stall_dump_segundos
                    and self._ultimo_dump_em < self._ultimo_pulso
                )
                if deve_dumpar:
                    self._ultimo_dump_em = agora
            _log(f"[nlu][heartbeat] etapa={etapa} | total={total:.1f}s | sem_progresso={idle:.1f}s")
            if deve_dumpar:
                _log(f"[nlu][stall] sem progresso há {idle:.1f}s na etapa {etapa}; dump de threads:")
                with contextlib.suppress(OSError, ValueError, AttributeError, io.UnsupportedOperation):
                    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)


def _verificar_prazo(prazo_monotonic: float | None, etapa: str) -> None:
    if prazo_monotonic is not None and time.monotonic() > prazo_monotonic:
        raise TimeoutError(f"tempo limite excedido na etapa {etapa}")


def principal(args, *, carregador=None, treinador=None):
    resumo = preflight(args)
    if resumo["preflight"]:
        return resumo
    if not resumo["autorizado"]:
        raise ValueError("treino exige autorização específica (--autorizacao-treino SIM)")
    carregador = carregador or _carregar_modelo
    treinador = treinador or _treinar
    return treinador(resumo, carregador)


def _aplicar_dropout_encoder(encoder, dropout: float | None) -> None:
    if dropout is None:
        return
    import torch

    valor = float(dropout)
    config_enc = getattr(encoder, "config", None)
    if config_enc is not None:
        for attr in (
            "attention_dropout",
            "mlp_dropout",
            "embedding_dropout",
            "hidden_dropout_prob",
            "attention_probs_dropout_prob",
        ):
            if hasattr(config_enc, attr):
                setattr(config_enc, attr, valor)
    if hasattr(encoder, "modules"):
        for modulo in encoder.modules():
            if isinstance(modulo, torch.nn.Dropout):
                modulo.p = valor


def _carregar_modelo(config: dict):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config["modelo"], revision=config["revisao"], use_fast=True,
    )
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("tokenizer fast com offsets é obrigatório")
    tokenizer.epidemai_pontuacao_terminal = config["modelo"] == "sagui-nlp/debertinha-ptbr-xsmall" or Path(
        config["modelo"]
    ).name == "modelo_debertinha"
    encoder = AutoModel.from_pretrained(
        config["modelo"], revision=config["revisao"], trust_remote_code=False,
    )
    return tokenizer, encoder


def _treinar(resumo: dict, carregador) -> dict:
    _configurar_ambiente_seguro()
    _ativar_faulthandler()

    import random
    import numpy as np
    import torch

    from epidemai.nlu.modelo_nlu import ModeloNLU
    from .ciclo_nlu import ajustar_nlu
    from .treino_nlu import anexar_tokens_ascii_mahalanobis, montar_exemplo

    config = resumo["config"]
    timeout_segundos = resumo.get("_timeout_segundos")
    prazo_monotonic = (
        time.monotonic() + float(timeout_segundos)
        if timeout_segundos is not None and float(timeout_segundos) > 0
        else None
    )
    heartbeat_segundos = float(resumo.get("_heartbeat_segundos") or 0.0)
    stall_dump_segundos = float(resumo.get("_stall_dump_segundos") or 0.0)
    monitor = _MonitorProgresso(
        heartbeat_segundos=heartbeat_segundos,
        stall_dump_segundos=stall_dump_segundos,
    )
    monitor.iniciar()

    modelo = None
    encoder = None
    exemplos = None
    dispositivo = torch.device("cpu")
    try:
        random.seed(config["semente"])
        np.random.seed(config["semente"] % (2**32))
        torch.manual_seed(config["semente"])
        dispositivo = torch.device("cuda" if resumo["autoriza_gpu"] and torch.cuda.is_available() else "cpu")
        if dispositivo.type == "cuda":
            torch.cuda.manual_seed_all(config["semente"])
        _log(
            f"[nlu] inicio | semente={config['semente']} | epocas={config['epocas']} | "
            f"treino={len(resumo['_anotacoes']['treino'])} | dev={len(resumo['_anotacoes']['desenvolvimento'])} | "
            f"dispositivo={dispositivo}"
        )

        _verificar_prazo(prazo_monotonic, "carga_modelo")
        monitor.marcar("carga_modelo")
        t_carga = time.monotonic()
        _log(f"[nlu] carregando tokenizer e encoder ({config['modelo']})...")
        tokenizer, encoder = carregador(config)
        _aplicar_dropout_encoder(encoder, config.get("encoder_dropout"))
        _log(f"[nlu] modelo carregado em {time.monotonic() - t_carga:.2f}s")

        _verificar_prazo(prazo_monotonic, "mover_dispositivo")
        monitor.marcar("mover_dispositivo")
        t_dev = time.monotonic()
        kwargs_modelo: dict = {
            "versao_contrato": config.get("versao_contrato", "1.0.0"),
            "dimensao": encoder.config.hidden_size,
            "cabecas_v5": bool(config.get("cabecas_v5", False)),
            "cabecas_v6": bool(config.get("cabecas_v6", False)),
            "usar_crf": config.get("usar_crf"),
        }
        if bool(config.get("cabecas_v7", False)):
            kwargs_modelo["cabecas_v7"] = True
        if config.get("logit_norm_tau") is not None:
            kwargs_modelo["logit_norm_tau"] = float(config["logit_norm_tau"])
        if "logit_norm_apenas_treino" in config:
            kwargs_modelo["logit_norm_apenas_treino"] = bool(config["logit_norm_apenas_treino"])
        if "p_gap_dropout" in config:
            kwargs_modelo["p_gap_dropout"] = float(config["p_gap_dropout"])
        modelo = ModeloNLU(encoder, **kwargs_modelo)
        modelo.to(dispositivo)
        if dispositivo.type == "cuda":
            torch.cuda.synchronize(dispositivo)
            nome_gpu = torch.cuda.get_device_name(dispositivo)
            _log(
                f"[nlu] modelo em cuda:{dispositivo.index or 0} ({nome_gpu}, "
                f"gpus_visiveis={torch.cuda.device_count()}) em {time.monotonic() - t_dev:.2f}s"
            )
        else:
            _log(f"[nlu] modelo em cpu em {time.monotonic() - t_dev:.2f}s")

        _verificar_prazo(prazo_monotonic, "tokenizacao")
        monitor.marcar("tokenizacao")
        t_tok = time.monotonic()
        exemplos = {}
        datas_ref = resumo.get("_datas_referencia") or {}
        usar_dt = bool(config.get("usar_data_referencia", False))
        quebrar_dig = bool(config.get("quebrar_digitos_datas", False))
        kwargs_tok = {"quebrar_digitos_datas": True} if quebrar_dig else {}
        for papel in resumo["_anotacoes"]:
            anotacoes = resumo["_anotacoes"][papel]
            exemplos[papel] = [
                montar_exemplo(
                    anotacao, tokenizer,
                    limite=config["limite"], orcamento_tokens=config["orcamento_tokens"],
                    data_referencia=datas_ref.get(anotacao.id) if usar_dt else None,
                    **kwargs_tok,
                )
                for anotacao in anotacoes
            ]
        if bool(config.get("usar_mahalanobis_ood", False)) and bool(
            config.get("mahalanobis_incluir_ascii", False)
        ):
            for papel_mah in ("treino", "dev_calibracao"):
                if papel_mah in exemplos:
                    anexar_tokens_ascii_mahalanobis(
                        exemplos[papel_mah],
                        tokenizer,
                        limite=config["limite"],
                        orcamento_tokens=config["orcamento_tokens"],
                        datas_referencia=datas_ref,
                        usar_data_referencia=usar_dt,
                        quebrar_digitos_datas=quebrar_dig,
                    )
        _log(
            f"[nlu] tokenizacao concluida ({len(exemplos['treino'])}+{len(exemplos['desenvolvimento'])}) "
            f"em {time.monotonic() - t_tok:.2f}s"
        )

        monitor.marcar("treino")
        return ajustar_nlu(
            modelo,
            exemplos["treino"],
            exemplos["desenvolvimento"],
            config=config,
            saida=Path(resumo["saida"]),
            hashes=resumo["hashes"],
            prazo_monotonic=prazo_monotonic,
            ao_progresso=lambda etapa, _dados: monitor.marcar(etapa),
            retomar=bool(resumo.get("retomar", False)),
            **({"dev_calibracao": exemplos["dev_calibracao"]} if "dev_calibracao" in exemplos else {}),
        )
    finally:
        monitor.parar()
        del modelo, encoder, exemplos
        gc.collect()
        if dispositivo.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    _configurar_ambiente_seguro()
    _ativar_faulthandler()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--manifesto-treino", type=Path, required=True)
    parser.add_argument("--manifesto-dev", type=Path, required=True)
    parser.add_argument("--manifesto-dev-calibracao", type=Path)
    parser.add_argument("--sha256-manifesto-dev-calibracao")
    parser.add_argument("--sha256-manifesto-treino", required=True)
    parser.add_argument("--sha256-manifesto-dev", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--autorizacao-treino", default=None)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--autoriza-gpu", action="store_true")
    parser.add_argument("--retomar", action="store_true")
    parser.add_argument("--timeout-segundos", type=float, default=None)
    parser.add_argument("--heartbeat-segundos", type=float, default=None)
    parser.add_argument("--json-completo", action="store_true")
    args = parser.parse_args()
    resultado = principal(args)
    if resultado.get("preflight") or args.json_completo:
        saida_stdout = {k: v for k, v in resultado.items() if not k.startswith("_")}
    else:
        saida_stdout = {
            "melhor_epoca": resultado["melhor_epoca"],
            "limiares": resultado["limiares"],
            "desenvolvimento": resultado["desenvolvimento"],
            "hashes": resultado["hashes"],
            "versoes": resultado["versoes"],
            "epocas_executadas": len(resultado.get("historico", [])),
            "metricas_json": str(Path(args.saida) / "metricas.json"),
        }
    print(json.dumps(saida_stdout, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
