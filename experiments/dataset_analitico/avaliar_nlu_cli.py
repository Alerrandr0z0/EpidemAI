"""Verificação de congelamento e avaliação confirmatória em modo offline."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import tempfile
import time
from pathlib import Path
from types import MappingProxyType

from .avaliacao_nlu_unificado import (
    avaliar_indices,
    avaliar_indices_estratificados,
    avaliar_seletivo_e_estratos,
)
from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, EntradaNLU, validar_anotacao
from epidemai.nlu.decodificacao_nlu import LimiaresNLU, PoliticaSeletivaNLU, calcular_confianca_saidas
from epidemai.nlu.inferencia_nlu import inferir_preparado
from .reserva_nlu import verificar_manifesto
from epidemai.nlu.tokens_nlu import preparar_entrada
from .treinar_nlu_cli import validar_config

_ARQUIVOS = ("config", "tokenizer", "codigo", "checkpoint", "manifesto")
_ARQUIVOS_COMPLETOS = (
    "config",
    "tokenizer",
    "tokenizer_config",
    "special_tokens_map",
    "modelo_config",
    "codigo",
    "checkpoint",
    "manifesto",
)
_ARQUIVOS_ESTRATIFICADOS = (*_ARQUIVOS_COMPLETOS[:-2], "catalogo", "checkpoint", "manifesto")
_VERSOES_PROTOCOLO = {
    "1.0.0": _ARQUIVOS,
    "1.1.0": _ARQUIVOS_COMPLETOS,
    "1.2.0": _ARQUIVOS_ESTRATIFICADOS,
    "1.3.0": _ARQUIVOS_ESTRATIFICADOS,
}


def _sha(dados: bytes) -> str:
    return hashlib.sha256(dados).hexdigest()


def _digest_valido(valor) -> bool:
    return isinstance(valor, str) and len(valor) == 64 and all(c in "0123456789abcdef" for c in valor)


def _ler_regular(caminho: Path) -> bytes:
    caminho = Path(caminho)
    if caminho.is_symlink() or not caminho.is_file():
        raise ValueError(f"arquivo ausente ou não regular: {caminho}")
    return caminho.read_bytes()


def _validar_limiares_protocolo(objeto: dict) -> dict:
    limiares = objeto.get("limiares")
    try:
        LimiaresNLU.model_validate(limiares)
        dados_limiares = json.dumps(limiares, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise ValueError("limiares inválidos") from exc
    if _sha(dados_limiares) != objeto.get("sha256_limiares"):
        raise ValueError("limiares divergentes")
    return dict(limiares)


def _validar_desenho_protocolo(objeto: dict) -> dict | None:
    desenho = objeto.get("desenho_amostral")
    if objeto.get("versao") not in {"1.2.0", "1.3.0"}:
        return desenho
    if (
        not isinstance(desenho, dict)
        or set(desenho) != {"plano", "semente", "ids_secundarios"}
        or not isinstance(desenho["plano"], dict)
        or type(desenho["semente"]) is not int
        or desenho["semente"] < 0
        or not isinstance(desenho["ids_secundarios"], list)
        or any(not isinstance(id_, str) or not id_.strip() for id_ in desenho["ids_secundarios"])
        or len(set(desenho["ids_secundarios"])) != len(desenho["ids_secundarios"])
    ):
        raise ValueError("desenho amostral inválido")
    return desenho


def _validar_politica_protocolo(objeto: dict) -> PoliticaSeletivaNLU | None:
    if objeto.get("versao") != "1.3.0":
        return None
    politica = objeto.get("politica_seletiva")
    try:
        validada = PoliticaSeletivaNLU.model_validate(politica)
        dados = json.dumps(politica, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise ValueError("política seletiva inválida") from exc
    if _sha(dados) != objeto.get("sha256_politica_seletiva"):
        raise ValueError("política seletiva divergente")
    return validada


def verificar_congelamento(arquivos: dict[str, Path], protocolo: Path, *, sha256_protocolo: str) -> dict:
    """Verifica hashes registrados e retorna snapshots, sem desserializar pesos.

    O hash externo do protocolo é obrigatório; por si só, ele não autentica
    sua origem, nem prova revisão, independência ou adequação estatística.
    O manifesto é lido somente após conferir os demais artefatos.
    """
    if not isinstance(arquivos, dict):
        raise ValueError("lista de artefatos incompatível")
    if not _digest_valido(sha256_protocolo):
        raise ValueError("hash externo do protocolo inválido")
    dados_protocolo = _ler_regular(protocolo)
    if _sha(dados_protocolo) != sha256_protocolo:
        raise ValueError("protocolo divergente")
    objeto = json.loads(dados_protocolo)
    if not isinstance(objeto, dict) or objeto.get("versao") not in _VERSOES_PROTOCOLO:
        raise ValueError("protocolo inválido")
    nomes = _VERSOES_PROTOCOLO[objeto["versao"]]
    if set(arquivos) != set(nomes):
        raise ValueError("lista de artefatos incompatível")
    hashes = objeto.get("hashes")
    if not isinstance(hashes, dict) or set(hashes) != set(nomes) or not all(map(_digest_valido, hashes.values())):
        raise ValueError("hashes de artefatos inválidos")
    limiares = _validar_limiares_protocolo(objeto)
    desenho = _validar_desenho_protocolo(objeto)
    politica = _validar_politica_protocolo(objeto)
    snapshots = {}
    for nome in nomes:
        conteudo = _ler_regular(arquivos[nome])
        if _sha(conteudo) != hashes[nome]:
            raise ValueError(f"{nome} divergente")
        snapshots[nome] = conteudo
    return {
        "hashes": dict(hashes),
        "sha256_protocolo": sha256_protocolo,
        "versao_protocolo": objeto["versao"],
        "sha256_limiares": objeto["sha256_limiares"],
        "_limiares": limiares,
        "_snapshots": snapshots,
        "_desenho": desenho,
        "_politica_seletiva": politica,
    }


def _carregar_referencias_confirmatorias(base: Path, manifesto: dict) -> list[AnotacaoNLU]:
    if not isinstance(manifesto, dict) or not isinstance(manifesto.get("arquivos"), list):
        raise ValueError("manifesto inválido")
    if any(not isinstance(e, dict) or e.get("papel") != "confirmatorio" for e in manifesto["arquivos"]):
        raise ValueError("manifesto contém papel incompatível")
    caminhos = verificar_manifesto(Path(base), manifesto, papel="confirmatorio")
    referencias = []
    for caminho, entrada in zip(caminhos, manifesto["arquivos"], strict=True):
        dados = caminho.read_bytes()
        if _sha(dados) != entrada["sha256"]:
            raise ValueError("dados alterados após verificação")
        lote = [AnotacaoNLU.model_validate_json(linha) for linha in dados.splitlines() if linha.strip()]
        if (
            len({a.id for a in lote}) != len(lote)
            or {a.id for a in lote} != set(entrada["ids"])
            or {a.familia_id for a in lote} != set(entrada["familias"])
        ):
            raise ValueError("metadados do manifesto divergem dos dados")
        referencias.extend(lote)
    familias_primarias = [a.familia_id for a in referencias if a.componentes]
    if len(set(familias_primarias)) != len(familias_primarias):
        raise ValueError("família primária duplicada")
    return referencias


def _validar_sorteio_protocolo(congelado: dict, referencias: list[AnotacaoNLU]) -> tuple[dict | None, dict | None]:
    if congelado["versao_protocolo"] not in {"1.2.0", "1.3.0"}:
        return None, None
    from .populacao_nlu import sortear_familias

    catalogo = json.loads(congelado["_snapshots"]["catalogo"])
    desenho = congelado["_desenho"]
    sorteadas = sortear_familias(catalogo, desenho["plano"], semente=desenho["semente"])
    esperadas = {f["chave_semantica"]: f["decisao_indice"] for f in sorteadas}
    observadas = {
        a.familia_id: min(a.componentes, key=lambda c: (c.trecho.inicio, c.trecho.fim)).decisao
        for a in referencias
        if a.componentes
    }
    secundarios = {a.id for a in referencias if not a.componentes}
    if observadas != esperadas or secundarios != set(desenho["ids_secundarios"]):
        raise ValueError("amostra não corresponde ao sorteio pré-registrado")
    return catalogo, desenho


def _percentil_ms(latencias: list[float], fracao: float) -> float | None:
    if not latencias:
        return None
    ordenadas = sorted(latencias)
    indice = min(len(ordenadas) - 1, max(0, math.ceil(fracao * len(ordenadas)) - 1))
    return round(ordenadas[indice], 3)


def _executar_predicoes_congeladas(
    referencias: list[AnotacaoNLU],
    prever,
    modelo: MappingProxyType,
    limiares: MappingProxyType,
) -> tuple[list[AnotacaoNLU | None], list[float], list[dict], list[float]]:
    previsoes: list[AnotacaoNLU | None] = []
    confiancas: list[float] = []
    falhas: list[dict] = []
    latencias_ms: list[float] = []
    com_confianca = getattr(prever, "com_confianca", None)

    for referencia in referencias:
        entrada = EntradaNLU.model_validate(referencia.entrada.model_dump())
        t0 = time.perf_counter()
        try:
            if callable(com_confianca):
                pred_bruta, conf = com_confianca(entrada, modelo, limiares)
            else:
                pred_bruta = prever(entrada, modelo, limiares)
                conf = 1.0 if getattr(pred_bruta, "componentes", None) else 0.0
            predicao = validar_anotacao(pred_bruta)
            if predicao.entrada != referencia.entrada:
                raise ValueError("entrada alterada")
        except Exception as exc:
            predicao = None
            conf = 0.0
            falhas.append({"id": referencia.id, "tipo": type(exc).__name__})
        latencias_ms.append((time.perf_counter() - t0) * 1000.0)
        previsoes.append(predicao)
        confiancas.append(float(conf))
    return previsoes, confiancas, falhas, latencias_ms


def avaliar_fixtures_congelado(
    base: Path,
    arquivos: dict[str, Path],
    protocolo: Path,
    *,
    sha256_protocolo: str,
    prever,
) -> dict:
    """Integra preflight e matching com preditor injetado; não carrega pesos.

    Para teste local, não para alegação confirmatória. O preditor só recebe
    entrada, snapshots de modelo e limiares. Não recebe manifesto ou gabarito.
    """
    if not callable(prever):
        raise ValueError("preditor é obrigatório")
    congelado = verificar_congelamento(arquivos, protocolo, sha256_protocolo=sha256_protocolo)
    snapshots = congelado["_snapshots"]
    manifesto = json.loads(snapshots["manifesto"])
    referencias = _carregar_referencias_confirmatorias(base, manifesto)
    catalogo, desenho = _validar_sorteio_protocolo(congelado, referencias)

    modelo = MappingProxyType({
        nome: conteudo for nome, conteudo in snapshots.items() if nome not in {"manifesto", "catalogo"}
    })
    limiares = MappingProxyType(congelado["_limiares"])
    previsoes, confiancas, falhas, latencias_ms = _executar_predicoes_congeladas(
        referencias, prever, modelo, limiares
    )
    resultado = {
        "avaliacao": avaliar_indices(referencias, previsoes),
        "falhas": falhas,
        "sha256_protocolo": congelado["sha256_protocolo"],
        "versao_protocolo": congelado["versao_protocolo"],
        "tokenizer_snapshot_completo": congelado["versao_protocolo"] in {"1.1.0", "1.2.0", "1.3.0"},
        "telemetria_execucao": {
            "total_pedidos": len(referencias),
            "latencia_ms_p50": _percentil_ms(latencias_ms, 0.50),
            "latencia_ms_p95": _percentil_ms(latencias_ms, 0.95),
        },
        "limitacoes": [
            "Preditor injetado, sem autenticação de execução nem custódia.",
            "Resultado descritivo; não é avaliação confirmatória.",
        ],
    }
    if congelado["versao_protocolo"] in {"1.2.0", "1.3.0"} and catalogo is not None and desenho is not None:
        resultado["finito"] = avaliar_indices_estratificados(
            catalogo, desenho["plano"], referencias, previsoes, semente=desenho["semente"]
        )["finito"]
    if congelado["versao_protocolo"] == "1.3.0":
        previsoes_totais = [
            pred if pred is not None else _previsao_falha_tecnica(ref)
            for ref, pred in zip(referencias, previsoes, strict=True)
        ]
        resultado["seletivo_e_estratos"] = avaliar_seletivo_e_estratos(
            referencias,
            previsoes_totais,
            confiancas=confiancas,
            politica=congelado["_politica_seletiva"],
        )
    return resultado


def _previsao_falha_tecnica(ref: AnotacaoNLU) -> AnotacaoNLU:
    return AnotacaoNLU(
        versao=ref.versao, id="falha-tecnica", familia_id="nao-atribuida",
        entrada=ref.entrada, componentes=[], esclarecimento="Falha técnica de inferência.",
    )


_ARQUIVOS_SNAPSHOT_MODELO = {
    "modelo_config": "config.json",
    "tokenizer": "tokenizer.json",
    "tokenizer_config": "tokenizer_config.json",
    "special_tokens_map": "special_tokens_map.json",
}


def _validar_metadata_consumidor(checkpoint: dict, config: dict) -> str:
    from epidemai.nlu.contrato_nlu_unificado import decisoes_para_versao
    from epidemai.nlu.servico import validar_metadata_checkpoint
    versao = config.get("versao_contrato", "1.0.0")
    embedded = checkpoint.get("config", {})
    if not isinstance(embedded, dict):
        raise ValueError("config do checkpoint deve ser dicionário")
    if versao == "2.0.0":
        validar_metadata_checkpoint(checkpoint, config, config["revisao"])
    for metadata in (checkpoint, embedded):
        for campo, esperado in (("versao_contrato", versao), ("revisao", config["revisao"])):
            if campo in metadata and metadata[campo] != esperado:
                raise ValueError(f"{campo} do checkpoint divergente")
        if "classes_decisao" in metadata and tuple(metadata["classes_decisao"]) != decisoes_para_versao(versao):
            raise ValueError("classes_decisao do checkpoint divergentes")
    # Localizadores (HF ID ou caminho) e seleção podem diferir; revisão e
    # arquitetura não. A integridade dos assets é verificada pelos snapshots.
    for campo in ("cabecas_v5", "cabecas_v6", "cabecas_v7", "usar_crf"):
        if campo in embedded and campo in config and embedded[campo] != config[campo]:
            raise ValueError(f"arquitetura do checkpoint divergente: {campo}")
    for chave in ("decisao.weight", "decisao.bias"):
        peso = checkpoint["modelo"].get(chave)
        if peso is not None and (peso.ndim < 1 or peso.shape[0] != len(decisoes_para_versao(versao))):
            raise ValueError("cabeça de decisão incompatível com versao_contrato")
    return versao


def _carregar_preditor_checkpoint(snapshots: dict[str, bytes]):
    """Materializa snapshots verificados em diretório temporário e carrega ModeloNLU offline."""
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    from epidemai.nlu.modelo_nlu import ModeloNLU

    faltantes = (set(_ARQUIVOS_SNAPSHOT_MODELO) | {"config", "checkpoint"}) - set(snapshots)
    if faltantes:
        raise ValueError(f"snapshots incompletos para carregar checkpoint: {sorted(faltantes)}")

    config_treino = json.loads(snapshots["config"])
    validar_config(config_treino)
    checkpoint = torch.load(io.BytesIO(snapshots["checkpoint"]), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("modelo"), dict):
        raise ValueError("checkpoint inválido: dicionário de pesos ausente")
    versao = _validar_metadata_consumidor(checkpoint, config_treino)

    with tempfile.TemporaryDirectory() as tmpdir:
        base_tmp = Path(tmpdir)
        for chave, nome_arquivo in _ARQUIVOS_SNAPSHOT_MODELO.items():
            destino = base_tmp / nome_arquivo
            destino.write_bytes(snapshots[chave])
            destino.chmod(0o444)

        encoder_config = AutoConfig.from_pretrained(base_tmp, local_files_only=True, trust_remote_code=False)
        encoder = AutoModel.from_config(encoder_config)
        tokenizer = AutoTokenizer.from_pretrained(base_tmp, local_files_only=True, use_fast=True)
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError("tokenizer fast com offsets é obrigatório")

    estado_modelo = checkpoint["modelo"]
    cfg_ckpt = checkpoint.get("config") if isinstance(checkpoint.get("config"), dict) else {}
    cabecas_v7 = (
        bool(config_treino.get("cabecas_v7", False))
        or bool(cfg_ckpt.get("cabecas_v7", False))
        or "attn_span_nucleo.weight" in estado_modelo
    )
    cabecas_v6 = (
        bool(config_treino.get("cabecas_v6", False))
        or cabecas_v7
        or "emb_sem_gap" in estado_modelo
    )
    cabecas_v5 = (
        bool(config_treino.get("cabecas_v5", False))
        or cabecas_v6
        or any(chave.startswith("contexto_spans.") for chave in estado_modelo)
    )
    usar_crf = (
        bool(config_treino["usar_crf"])
        if "usar_crf" in config_treino
        else any(chave.startswith("crf_bio.") for chave in estado_modelo)
    )
    logit_norm_tau = config_treino.get("logit_norm_tau")
    if logit_norm_tau is None:
        logit_norm_tau = cfg_ckpt.get("logit_norm_tau", checkpoint.get("logit_norm_tau"))
    kwargs_modelo: dict = {
        "versao_contrato": versao,
        "dimensao": encoder.config.hidden_size,
        "cabecas_v5": cabecas_v5,
        "cabecas_v6": cabecas_v6,
        "usar_crf": usar_crf,
    }
    if cabecas_v7:
        kwargs_modelo["cabecas_v7"] = True
    if logit_norm_tau is not None:
        kwargs_modelo["logit_norm_tau"] = float(logit_norm_tau)
    if "logit_norm_apenas_treino" in config_treino or "logit_norm_apenas_treino" in cfg_ckpt:
        kwargs_modelo["logit_norm_apenas_treino"] = bool(
            config_treino.get("logit_norm_apenas_treino", cfg_ckpt.get("logit_norm_apenas_treino", False))
        )
    modelo = ModeloNLU(encoder, **kwargs_modelo)
    pesos_fp32 = {
        k: (v.float() if torch.is_floating_point(v) else v)
        for k, v in estado_modelo.items()
    }
    modelo.load_state_dict(pesos_fp32, strict=True)
    modelo.eval()
    limite = config_treino["limite"]
    orcamento_tokens = config_treino["orcamento_tokens"]
    decodificacao_dag = bool(config_treino.get("decodificacao_dag", False))
    decodificacao_global_dag = bool(config_treino.get("decodificacao_global_dag", False))
    absorver_spans_ponte = bool(config_treino.get("absorver_spans_ponte", False))
    fallback_por_componente = bool(config_treino.get("fallback_por_componente", False))
    quebrar_digitos_datas = bool(
        config_treino.get("quebrar_digitos_datas", cfg_ckpt.get("quebrar_digitos_datas", False))
    )
    temperatura_decisao = float(cfg_ckpt.get("temperatura_decisao", config_treino.get("temperatura_decisao", 1.0)))
    modo_confianca = config_treino.get("modo_confianca_seletiva", "minimo")

    def _limiares_de_chamada(modelo_ou_limiares=None, limiares=None) -> LimiaresNLU:
        alvo_limiares = limiares if limiares is not None else modelo_ou_limiares
        if alvo_limiares is None:
            raise ValueError("limiares são obrigatórios para inferência")
        return (
            alvo_limiares
            if isinstance(alvo_limiares, LimiaresNLU)
            else LimiaresNLU.model_validate(dict(alvo_limiares))
        )

    def prever_com_confianca(entrada: EntradaNLU, modelo_ou_limiares=None, limiares=None) -> tuple[AnotacaoNLU, float]:
        limiares_validados = _limiares_de_chamada(modelo_ou_limiares, limiares)
        tokens = preparar_entrada(
            entrada,
            tokenizer,
            limite=limite,
            orcamento_tokens=orcamento_tokens,
            quebrar_digitos_datas=quebrar_digitos_datas,
        )
        anotacao, saidas, spans = inferir_preparado(
            modelo,
            entrada,
            tokens,
            limiares_validados,
            decodificacao_dag=decodificacao_dag,
            decodificacao_global_dag=decodificacao_global_dag,
            absorver_spans_ponte=absorver_spans_ponte,
            fallback_por_componente=fallback_por_componente,
            temperatura_decisao=temperatura_decisao,
        )
        conf = (
            float(
                calcular_confianca_saidas(
                    saidas,
                    spans,
                    limiares=limiares_validados,
                    modo_confianca=modo_confianca,
                    temperatura_decisao=temperatura_decisao,
                )
            )
            if (anotacao.esclarecimento is None and saidas is not None and spans)
            else 0.0
        )
        return anotacao, conf

    def prever(entrada: EntradaNLU, modelo_ou_limiares=None, limiares=None) -> AnotacaoNLU:
        return prever_com_confianca(entrada, modelo_ou_limiares, limiares)[0]

    prever.com_confianca = prever_com_confianca
    return prever, checkpoint.get("epoca")


def criar_preditor_checkpoint(snapshots: dict[str, bytes]):
    """Retorna preditor offline carregado a partir de snapshots já verificados."""
    prever, _ = _carregar_preditor_checkpoint(snapshots)
    return prever


def avaliar_checkpoint_congelado(
    base: Path, arquivos: dict[str, Path], protocolo: Path, *, sha256_protocolo: str
) -> dict:
    """Verifica hashes de protocolo/snapshots, carrega checkpoint offline e avalia a amostra."""
    verificado = verificar_congelamento(arquivos, protocolo, sha256_protocolo=sha256_protocolo)
    prever, melhor_epoca = _carregar_preditor_checkpoint(verificado["_snapshots"])
    resultado = avaliar_fixtures_congelado(
        base, arquivos, protocolo, sha256_protocolo=sha256_protocolo, prever=prever
    )
    resultado["modo_avaliacao"] = "checkpoint_congelado_offline"
    resultado["melhor_epoca_checkpoint"] = melhor_epoca
    resultado["limitacoes"] = [
        "Avaliação offline sobre checkpoint congelado sem acesso à internet.",
        "Resultados dependem do desenho e rotulagem pré-registrados no protocolo; não substituem auditoria humana.",
    ]
    return resultado


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--protocolo", type=Path, required=True)
    parser.add_argument("--sha256-protocolo", required=True)
    parser.add_argument("--arquivos", type=Path, required=True)
    parser.add_argument("--saida", type=Path, default=None)
    args = parser.parse_args(argv)

    mapeamento = json.loads(Path(args.arquivos).read_text(encoding="utf-8"))
    if not isinstance(mapeamento, dict):
        raise ValueError("arquivo de mapeamento deve ser um objeto JSON")
    arquivos = {chave: Path(caminho) for chave, caminho in mapeamento.items()}

    resultado = avaliar_checkpoint_congelado(
        args.base, arquivos, args.protocolo, sha256_protocolo=args.sha256_protocolo
    )
    conteudo = json.dumps(resultado, ensure_ascii=False, indent=2) + "\n"
    if args.saida is not None:
        args.saida.parent.mkdir(parents=True, exist_ok=True)
        args.saida.write_text(conteudo, encoding="utf-8")
    print(conteudo, end="")
    return resultado


if __name__ == "__main__":
    main()
