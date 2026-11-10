"""Amostragem finita estratificada de famílias sintéticas pré-catalogadas.

Os resultados se referem somente ao catálogo, não a usuários reais. Chaves e
fontes declaradas não provam que famílias sejam semanticamente independentes.
"""

from __future__ import annotations

import hashlib
import json
import math
import random

DECISOES = ("executar", "clarificar", "fora_escopo", "nao_respondível")
DESENHO = "estratificado_srs_sem_reposicao"


def validar_populacao(catalogo: dict) -> dict:
    """Valida o catálogo estruturalmente, sem atestar seus rótulos ou fontes."""
    if not isinstance(catalogo, dict):
        raise ValueError("catálogo inválido")
    familias = catalogo.get("familias")
    if not isinstance(familias, list) or not familias:
        raise ValueError("catálogo exige famílias")
    chaves: set[str] = set()
    for familia in familias:
        if not isinstance(familia, dict):
            raise ValueError("família inválida")
        chave = familia.get("chave_semantica")
        if not isinstance(chave, str) or not chave.strip():
            raise ValueError("chave semântica inválida")
        chave = chave.strip()
        if chave in chaves:
            raise ValueError("família duplicada")
        chaves.add(chave)
    for familia in familias:
        if not isinstance(familia.get("fonte"), str) or not familia["fonte"].strip():
            raise ValueError("fonte ausente")
    if catalogo.get("desenho") != DESENHO:
        raise ValueError("desenho não suportado")
    for familia in familias:
        if "peso" in familia:
            raise ValueError("peso não suportado neste desenho")
        if type(familia.get("elegivel")) is not bool:
            raise ValueError("elegibilidade deve ser booleana")
        if familia.get("particao") not in {"treino", "desenvolvimento", "avaliacao", "piloto"}:
            raise ValueError("partição inválida")
        if familia["elegivel"] and familia.get("decisao_indice") not in DECISOES:
            raise ValueError("decisão do índice inválida")
        if not familia["elegivel"] and familia.get("decisao_indice") is not None:
            raise ValueError("família inelegível não tem índice")
    return catalogo


def _estratos(catalogo: dict) -> dict[str, list[dict]]:
    validar_populacao(catalogo)
    if catalogo.get("status") == "exploratorio_nao_confirmatorio":
        raise ValueError("catálogo exploratório não é reserva confirmatória")
    if catalogo.get("status") != "confirmatorio_pre_registrado":
        raise ValueError("pré-registro explícito do catálogo é obrigatório")
    return {
        decisao: [f for f in catalogo["familias"] if f["particao"] == "avaliacao"
                  and f["elegivel"] and f["decisao_indice"] == decisao]
        for decisao in DECISOES
    }


def dimensionar_avaliacao(catalogo: dict, *, margem: float = 0.05, alpha: float = 0.05) -> dict:
    """Dimensiona por limite de Hoeffding–Serfling bilateral e Bonferroni.

    Para cada estrato com N famílias, escolhe o menor n cuja cota conservadora
    zere por censo ou satisfaça 2 exp(-2 n m² / (1-(n-1)/N)) <= alpha/4.
    Isto não valida o universo nem certifica a referência de anotação.
    """
    for valor, nome in ((margem, "margem"), (alpha, "alpha")):
        if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not math.isfinite(valor) or not 0 < valor < 1:
            raise ValueError(f"{nome} deve estar entre 0 e 1")
    estratos = _estratos(catalogo)
    if any(not familias for familias in estratos.values()):
        raise ValueError("estrato sem famílias elegíveis")
    limite = math.log(8 / alpha) / (2 * margem * margem)
    n_por_decisao = {
        decisao: min(len(familias), math.ceil(limite * (len(familias) + 1) / (len(familias) + limite)))
        for decisao, familias in estratos.items()
    }
    serializado = json.dumps(catalogo, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")
    return {"desenho": DESENHO, "metodo": "hoeffding_serfling_bonferroni",
            "margem": margem, "alpha": alpha, "n_por_decisao": n_por_decisao,
            "N_por_decisao": {d: len(f) for d, f in estratos.items()},
            "sha256_catalogo_canonico": hashlib.sha256(serializado).hexdigest()}


def intervalo_recall_finito(acertos: int, n: int, N: int, *, alpha: float = 0.05) -> tuple[float, float]:
    """Intervalo simultâneo conservador para um dos quatro estratos SRS."""
    if any(type(v) is not int for v in (acertos, n, N)) or not 0 <= acertos <= n <= N or n < 1:
        raise ValueError("contagens inválidas")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha deve estar entre 0 e 1")
    media = acertos / n
    if n == N:
        return media, media
    raio = math.sqrt((1 - (n - 1) / N) * math.log(8 / alpha) / (2 * n))
    return max(0.0, media - raio), min(1.0, media + raio)


def sortear_familias(catalogo: dict, plano: dict, *, semente: int) -> list[dict]:
    """SRS sem reposição independente em cada classe, com RNG local."""
    if type(semente) is not int or semente < 0:
        raise ValueError("semente deve ser inteiro não negativo")
    estratos = _estratos(catalogo)
    if not isinstance(plano, dict) or plano.get("desenho") != DESENHO:
        raise ValueError("desenho incompatível")
    esperado = dimensionar_avaliacao(catalogo, margem=plano.get("margem"), alpha=plano.get("alpha"))
    if plano.get("sha256_catalogo_canonico") != esperado["sha256_catalogo_canonico"]:
        raise ValueError("catálogo alterado após dimensionamento")
    if plano != esperado:
        raise ValueError("dimensionamento alterado")
    ns = plano.get("n_por_decisao")
    if not isinstance(ns, dict) or set(ns) != set(DECISOES):
        raise ValueError("tamanhos de estrato inválidos")
    for decisao, familias in estratos.items():
        n = ns[decisao]
        if type(n) is not int or not 1 <= n <= len(familias):
            raise ValueError("tamanho de estrato inválido")
    rng = random.Random(semente)
    return [
        {**familia, "probabilidade_selecao": ns[decisao] / len(familias)}
        for decisao, familias in estratos.items()
        for familia in rng.sample(familias, ns[decisao])
    ]


def avaliar_amostra_finita(catalogo: dict, plano: dict, registros: list[dict], *, semente: int) -> dict:
    """Resume acertos já associados externamente, apenas para a amostra sorteada.

    Não verifica spans, checkpoint, rótulos nem custódia: cabe ao avaliador
    congelado produzir os acertos e ao protocolo comprovar a segregação.
    """
    sorteadas = sortear_familias(catalogo, plano, semente=semente)
    esperadas = {familia["chave_semantica"]: familia for familia in sorteadas}
    if not isinstance(registros, list) or len(registros) != len(esperadas):
        raise ValueError("amostra incompleta ou com duplicatas")
    vistos: set[str] = set()
    contagens = {decisao: 0 for decisao in DECISOES}
    for registro in registros:
        if not isinstance(registro, dict):
            raise ValueError("registro de amostra inválido")
        chave = registro.get("chave_semantica")
        if not isinstance(chave, str) or chave not in esperadas or chave in vistos:
            raise ValueError("amostra contém família inesperada ou duplicada")
        decisao = esperadas[chave]["decisao_indice"]
        if registro.get("decisao_ouro") != decisao:
            raise ValueError("classe difere do pré-registro")
        if type(registro.get("acerto")) is not bool:
            raise ValueError("acerto deve ser booleano; omissões contam como erro")
        vistos.add(chave)
        contagens[decisao] += int(registro["acerto"])
    decisoes = {}
    for decisao in DECISOES:
        n = plano["n_por_decisao"][decisao]
        N = plano["N_por_decisao"][decisao]
        intervalo = intervalo_recall_finito(contagens[decisao], n, N, alpha=plano["alpha"])
        decisoes[decisao] = {"acertos": contagens[decisao], "total": n, "populacao": N,
                            "recall": contagens[decisao] / n, "intervalo": intervalo,
                            "meia_largura": (intervalo[1] - intervalo[0]) / 2}
    return {"decisoes": decisoes, "metodo": plano["metodo"],
            "sha256_catalogo_canonico": plano["sha256_catalogo_canonico"],
            "limitacoes": ["Inferência somente para o catálogo finito declarado.",
                           "Acertos e segregação não são validados por esta função."]}
