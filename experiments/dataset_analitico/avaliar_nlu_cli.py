"""Verificação de congelamento e avaliação confirmatória em modo offline."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tempfile
from pathlib import Path
from types import MappingProxyType

from .avaliacao_nlu_unificado import avaliar_indices, avaliar_indices_estratificados
from .contrato_nlu_unificado import AnotacaoNLU, EntradaNLU, validar_anotacao
from .decodificacao_nlu import LimiaresNLU
from .inferencia_nlu import prever_entrada
from .reserva_nlu import verificar_manifesto
from .treinar_nlu_cli import validar_config

_ARQUIVOS = ("config", "tokenizer", "codigo", "checkpoint", "manifesto")
_ARQUIVOS_COMPLETOS = ("config", "tokenizer", "tokenizer_config", "special_tokens_map",
                       "modelo_config", "codigo", "checkpoint", "manifesto")
_ARQUIVOS_ESTRATIFICADOS = (*_ARQUIVOS_COMPLETOS[:-2], "catalogo", "checkpoint", "manifesto")


def _sha(dados: bytes) -> str:
    return hashlib.sha256(dados).hexdigest()


def _digest_valido(valor) -> bool:
    return isinstance(valor, str) and len(valor) == 64 and all(c in "0123456789abcdef" for c in valor)


def _ler_regular(caminho: Path) -> bytes:
    caminho = Path(caminho)
    if caminho.is_symlink() or not caminho.is_file():
        raise ValueError(f"arquivo ausente ou não regular: {caminho}")
    return caminho.read_bytes()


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
    if not isinstance(objeto, dict) or objeto.get("versao") not in {"1.0.0", "1.1.0", "1.2.0"}:
        raise ValueError("protocolo inválido")
    nomes = {"1.0.0": _ARQUIVOS, "1.1.0": _ARQUIVOS_COMPLETOS,
             "1.2.0": _ARQUIVOS_ESTRATIFICADOS}[objeto["versao"]]
    if set(arquivos) != set(nomes):
        raise ValueError("lista de artefatos incompatível")
    hashes = objeto.get("hashes")
    if not isinstance(hashes, dict) or set(hashes) != set(nomes) or not all(map(_digest_valido, hashes.values())):
        raise ValueError("hashes de artefatos inválidos")
    limiares = objeto.get("limiares")
    try:
        LimiaresNLU.model_validate(limiares)
        dados_limiares = json.dumps(limiares, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError) as exc:
        raise ValueError("limiares inválidos") from exc
    if _sha(dados_limiares) != objeto.get("sha256_limiares"):
        raise ValueError("limiares divergentes")
    desenho = objeto.get("desenho_amostral")
    if objeto["versao"] == "1.2.0" and (
        not isinstance(desenho, dict) or set(desenho) != {"plano", "semente", "ids_secundarios"}
        or not isinstance(desenho["plano"], dict) or type(desenho["semente"]) is not int
        or desenho["semente"] < 0 or not isinstance(desenho["ids_secundarios"], list)
        or any(not isinstance(id_, str) or not id_.strip() for id_ in desenho["ids_secundarios"])
        or len(set(desenho["ids_secundarios"])) != len(desenho["ids_secundarios"])
    ):
        raise ValueError("desenho amostral inválido")
    snapshots = {}
    for nome in nomes:
        conteudo = _ler_regular(arquivos[nome])
        if _sha(conteudo) != hashes[nome]:
            raise ValueError(f"{nome} divergente")
        snapshots[nome] = conteudo
    return {"hashes": dict(hashes), "sha256_protocolo": sha256_protocolo, "versao_protocolo": objeto["versao"],
            "sha256_limiares": objeto["sha256_limiares"], "_limiares": dict(limiares),
            "_snapshots": snapshots, "_desenho": desenho}


def avaliar_fixtures_congelado(base: Path, arquivos: dict[str, Path], protocolo: Path, *,
                               sha256_protocolo: str, prever) -> dict:
    """Integra preflight e matching com preditor injetado; não carrega pesos.

    Para teste local, não para alegação confirmatória. O preditor só recebe
    entrada, snapshots de modelo e limiares. Não recebe manifesto ou gabarito.
    """
    if not callable(prever):
        raise ValueError("preditor é obrigatório")
    congelado = verificar_congelamento(arquivos, protocolo, sha256_protocolo=sha256_protocolo)
    snapshots = congelado["_snapshots"]
    manifesto = json.loads(snapshots["manifesto"])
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
        if (len({a.id for a in lote}) != len(lote) or {a.id for a in lote} != set(entrada["ids"])
                or {a.familia_id for a in lote} != set(entrada["familias"])):
            raise ValueError("metadados do manifesto divergem dos dados")
        referencias.extend(lote)
    familias_primarias = [a.familia_id for a in referencias if a.componentes]
    if len(set(familias_primarias)) != len(familias_primarias):
        raise ValueError("família primária duplicada")
    if congelado["versao_protocolo"] == "1.2.0":
        from .populacao_nlu import sortear_familias

        catalogo = json.loads(snapshots["catalogo"])
        desenho = congelado["_desenho"]
        sorteadas = sortear_familias(catalogo, desenho["plano"], semente=desenho["semente"])
        esperadas = {f["chave_semantica"]: f["decisao_indice"] for f in sorteadas}
        observadas = {a.familia_id: min(a.componentes, key=lambda c: (c.trecho.inicio, c.trecho.fim)).decisao
                      for a in referencias if a.componentes}
        secundarios = {a.id for a in referencias if not a.componentes}
        if observadas != esperadas or secundarios != set(desenho["ids_secundarios"]):
            raise ValueError("amostra não corresponde ao sorteio pré-registrado")
    modelo = MappingProxyType({nome: conteudo for nome, conteudo in snapshots.items()
                               if nome not in {"manifesto", "catalogo"}})
    limiares = MappingProxyType(congelado["_limiares"])
    previsoes = []
    falhas = []
    for referencia in referencias:
        entrada = EntradaNLU.model_validate(referencia.entrada.model_dump())
        try:
            predicao = validar_anotacao(prever(entrada, modelo, limiares))
            if predicao.entrada != referencia.entrada:
                raise ValueError("entrada alterada")
        except Exception as exc:
            predicao = None
            falhas.append({"id": referencia.id, "tipo": type(exc).__name__})
        previsoes.append(predicao)
    resultado = {"avaliacao": avaliar_indices(referencias, previsoes), "falhas": falhas,
            "sha256_protocolo": congelado["sha256_protocolo"],
            "tokenizer_snapshot_completo": congelado["versao_protocolo"] in {"1.1.0", "1.2.0"},
            "limitacoes": ["Preditor injetado, sem autenticação de execução nem custódia.",
                           "Resultado descritivo; não é avaliação confirmatória."]}
    if congelado["versao_protocolo"] == "1.2.0":
        resultado["finito"] = avaliar_indices_estratificados(
            catalogo, desenho["plano"], referencias, previsoes, semente=desenho["semente"]
        )["finito"]
    return resultado


_ARQUIVOS_SNAPSHOT_MODELO = {
    "modelo_config": "config.json",
    "tokenizer": "tokenizer.json",
    "tokenizer_config": "tokenizer_config.json",
    "special_tokens_map": "special_tokens_map.json",
}


def _carregar_preditor_checkpoint(snapshots: dict[str, bytes]):
    """Materializa snapshots verificados em diretório temporário e carrega ModeloNLU offline."""
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    from .modelo_nlu import ModeloNLU

    faltantes = (set(_ARQUIVOS_SNAPSHOT_MODELO) | {"config", "checkpoint"}) - set(snapshots)
    if faltantes:
        raise ValueError(f"snapshots incompletos para carregar checkpoint: {sorted(faltantes)}")

    config_treino = json.loads(snapshots["config"])
    validar_config(config_treino)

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

    checkpoint = torch.load(io.BytesIO(snapshots["checkpoint"]), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("modelo"), dict):
        raise ValueError("checkpoint inválido: dicionário de pesos ausente")

    cabecas_v5 = bool(config_treino.get("cabecas_v5", False)) or any(
        chave.startswith("contexto_spans.") for chave in checkpoint["modelo"]
    )
    modelo = ModeloNLU(encoder, dimensao=encoder.config.hidden_size, cabecas_v5=cabecas_v5)
    modelo.load_state_dict(checkpoint["modelo"], strict=True)
    modelo.eval()
    limite = config_treino["limite"]
    orcamento_tokens = config_treino["orcamento_tokens"]
    decodificacao_dag = bool(config_treino.get("decodificacao_dag", False))

    def prever(entrada: EntradaNLU, modelo_ou_limiares=None, limiares=None):
        alvo_limiares = limiares if limiares is not None else modelo_ou_limiares
        if alvo_limiares is None:
            raise ValueError("limiares são obrigatórios para inferência")
        limiares_validados = (
            alvo_limiares
            if isinstance(alvo_limiares, LimiaresNLU)
            else LimiaresNLU.model_validate(dict(alvo_limiares))
        )
        return prever_entrada(
            modelo,
            entrada,
            tokenizer,
            limite=limite,
            orcamento_tokens=orcamento_tokens,
            limiares=limiares_validados,
            decodificacao_dag=decodificacao_dag,
        )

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
