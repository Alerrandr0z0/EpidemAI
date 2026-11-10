"""Pré-verificação de congelamento; nenhuma inferência ou reserva é aberta aqui.

Protótipo local: não implementa ainda a avaliação de checkpoint do plano.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import MappingProxyType

from .avaliacao_nlu_unificado import avaliar_indices, avaliar_indices_estratificados
from .contrato_nlu_unificado import AnotacaoNLU, EntradaNLU, validar_anotacao
from .decodificacao_nlu import LimiaresNLU
from .reserva_nlu import verificar_manifesto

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
