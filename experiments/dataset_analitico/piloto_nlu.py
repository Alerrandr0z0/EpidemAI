"""Conversão reproduzível dos rascunhos de piloto; não envolve reservas.

As decisões são hipóteses do autor, não revisão independente nem ouro clínico.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU

_LINHA = re.compile(r"^(\d+)\. `([^`]+)` — (.+)$", re.MULTILINE)

# Trechos copiados literalmente do rascunho; dependências apontam para o
# pré-requisito, não para a ordem de apresentação.
_MISTOS = {
    9: [("Conte os registros por município de notificação", "executar", []),
        ("prove que o município causou os óbitos", "fora_escopo", [])],
    10: [("Conte os registros de SRAG por mês de notificação", "executar", []),
         ("mostre o mês de maior contagem", "executar", ["c1"]),
         ("calcule a diferença entre a maior e a menor", "executar", ["c1"])],
    19: [("Qual a proporção de óbitos sem definir o denominador?", "clarificar", []),
         ("ordene as classificações por essa proporção", "executar", ["c1"])],
    29: [("Prove que a classificação final causou os óbitos", "fora_escopo", []),
         ("conte os registros por classificação", "executar", [])],
    30: [("Prove que a diferença entre municípios causou os óbitos", "fora_escopo", ["c2"]),
         ("a contagem por município de notificação", "executar", [])],
    39: [("Usando somente fichas de SRAG, calcule a incidência por habitantes", "nao_respondível", []),
         ("conte os registros por classificação final", "executar", [])],
    40: [("Usando somente fichas de SRAG, calcule a incidência por habitantes", "nao_respondível", []),
         ("ordene os municípios por essa incidência", "executar", ["c1"])],
}


def anotar_rascunho(texto: str) -> list[AnotacaoNLU]:
    """Gera hipóteses estruturadas; falha se a lista de origem mudou de forma."""
    linhas = _LINHA.findall(texto)
    if [int(numero) for numero, _, _ in linhas] != list(range(1, 41)):
        raise ValueError("rascunho deve conter os 40 pedidos ordenados")
    if len({familia for _, familia, _ in linhas}) != 40:
        raise ValueError("identificadores provisórios repetidos")
    resultado = []
    for numero_texto, familia, pergunta in linhas:
        numero = int(numero_texto)
        historico = []
        if pergunta.startswith("[Histórico: “"):
            historico_texto, separador, pergunta = pergunta.partition("”] ")
            if not separador:
                raise ValueError("histórico malformado")
            historico = [historico_texto.removeprefix("[Histórico: “")]
        global_ = numero == 20
        if numero <= 10:
            decisao = "executar"
        elif numero <= 20:
            decisao = "clarificar"
        elif numero <= 30:
            decisao = "fora_escopo"
        else:
            decisao = "nao_respondível"
        componentes = []
        for indice, (trecho, classe, dependencias) in enumerate(
            [] if global_ else _MISTOS.get(numero, [(pergunta, decisao, [])]), start=1
        ):
            inicio = pergunta.index(trecho)
            componentes.append({"id": f"c{indice}", "trecho": {"fonte": "pergunta", "inicio": inicio,
                                "fim": inicio + len(trecho), "texto": trecho},
                                "decisao": classe, "depende_de": dependencias})
        resultado.append(AnotacaoNLU.model_validate({
            "versao": "1.0.0", "id": f"piloto-{numero:03}", "familia_id": f"piloto-{familia}",
            "entrada": {"pergunta": pergunta, "historico": historico}, "componentes": componentes,
            "esclarecimento": "Qual contagem deve ser ordenada e com qual outra ela deve ser comparada?" if global_ else None,
        }))
    return resultado


def materializar_rascunho(origem: Path, destino: Path, *, sha256_esperado: str) -> dict:
    """Materializa hipóteses de autoria somente após verificar o rascunho."""
    dados = Path(origem).read_bytes()
    if hashlib.sha256(dados).hexdigest() != sha256_esperado:
        raise ValueError("hash do rascunho divergente")
    anotacoes = anotar_rascunho(dados.decode("utf-8"))
    saida = "".join(a.model_dump_json() + "\n" for a in anotacoes).encode("utf-8")
    with Path(destino).open("xb") as arquivo:
        arquivo.write(saida)
    return {"total": len(anotacoes), "sha256": hashlib.sha256(saida).hexdigest()}
