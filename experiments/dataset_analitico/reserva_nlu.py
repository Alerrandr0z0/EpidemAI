"""Revisão humana e manifesto de reservas experimentais.

O manifesto registra o que deve ser carregado; o hash é comparado com o
conteúdo real, nunca recalculado para aceitar uma alteração. Este módulo não
abre reservas históricas nem decide aprovação por concordância.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Literal

from epidemai.nlu.contrato_nlu_unificado import DECISOES, AnotacaoNLU

PAPEIS = ("treino", "desenvolvimento", "confirmatorio")


def _texto(valor) -> bool:
    return isinstance(valor, str) and bool(valor.strip())


def _primeiro_componente(anotacao: AnotacaoNLU) -> str | None:
    if not anotacao.componentes:
        return None
    return min(
        anotacao.componentes,
        key=lambda componente: (componente.trecho.inicio, componente.trecho.fim),
    ).id


def _avaliar_revisao(anotacao: AnotacaoNLU, revisao: dict) -> tuple[str, str | None, str | None]:
    """Devolve (estado, decisao_humana, motivo)."""
    autor = revisao.get("autor")
    revisor = revisao.get("revisor")
    if not _texto(autor) or not _texto(revisor):
        return "pendente", None, "revisão sem autor ou revisor"
    if autor.strip() == revisor.strip():
        return "pendente", None, "revisor igual ao autor"
    if revisao.get("revisao_cega") is not True:
        return "pendente", None, "primeira revisão não foi cega"

    desacordo = revisao.get("desacordo")
    if not isinstance(desacordo, bool):
        return "pendente", None, "desacordo não registrado"

    adjudicador = revisao.get("adjudicador")
    if desacordo:
        if not _texto(adjudicador):
            return "pendente", None, "desacordo sem adjudicação"
        if adjudicador.strip() in (autor.strip(), revisor.strip()):
            return "erro", None, "adjudicador deve ser terceiro distinto"

    indice = revisao.get("componente_indice")
    if not anotacao.componentes:
        if indice is not None or revisao.get("decisao_humana") is not None:
            return "erro", None, "esclarecimento global não admite índice ou decisão fictícia"
        if revisao.get("esclarecimento_revisado") != anotacao.esclarecimento:
            return "erro", None, "esclarecimento revisado diverge da anotação"
        return "aprovado", None, None
    if not _texto(indice):
        return "erro", None, "componente-índice não informado"
    if indice != _primeiro_componente(anotacao):
        return "erro", None, "componente-índice deve ser o primeiro em ordem textual"

    decisao = revisao.get("decisao_humana")
    if decisao not in DECISOES:
        return "erro", None, "decisão humana inválida"

    componente = next(c for c in anotacao.componentes if c.id == indice)
    if decisao != componente.decisao:
        return "erro", None, "decisão final diverge da anotação; atualize e revise o artefato"

    return "aprovado", decisao, None


def validar_revisoes(anotacoes: list[AnotacaoNLU], revisoes: list[dict], *,
                     modo: Literal["humano", "ia_exploratoria"] = "humano",
                     finalidade: Literal["corpus", "amostra_primaria"] = "amostra_primaria",
                     particoes: dict[str, str] | None = None) -> dict:
    """Classifica anotações em aprovadas, pendentes e erros.

    Aprovação exige revisão cega, revisor distinto do autor e adjudicação
    registrada quando houver desacordo. Em corpus, variantes da mesma família
    são permitidas somente na mesma partição e não contam como amostra primária.
    """
    if not isinstance(anotacoes, list) or not isinstance(revisoes, list):
        raise ValueError("anotações e revisões devem ser listas")
    if modo not in {"humano", "ia_exploratoria"}:
        raise ValueError("modo de revisão inválido")
    if finalidade not in {"corpus", "amostra_primaria"}:
        raise ValueError("finalidade inválida")
    if finalidade == "corpus" and (
        not isinstance(particoes, dict) or set(particoes) != {a.id for a in anotacoes}
        or any(papel not in (*PAPEIS, "piloto") for papel in particoes.values())
    ):
        raise ValueError("partições obrigatórias e válidas para cada anotação")

    por_id: dict[str, dict] = {}
    erros: list[dict] = []
    for revisao in revisoes:
        if not isinstance(revisao, dict):
            erros.append({"id": None, "motivo": "revisão não é objeto"})
            continue
        id_ = revisao.get("id")
        if not _texto(id_):
            erros.append({"id": id_, "motivo": "revisão sem id"})
            continue
        if id_ in por_id:
            erros.append({"id": id_, "motivo": "revisões duplicadas para o mesmo exemplo"})
            continue
        por_id[id_] = revisao

    ids_com_erro = {erro["id"] for erro in erros}
    aprovados: list[tuple[str, str, str | None]] = []
    exploratorios: list[str] = []
    revisoes_cadeia: list[str] = []
    elegiveis_primarios: list[str] = []
    pendentes: list[dict] = []

    contagens = Counter(a.familia_id for a in anotacoes)
    familias_repetidas = {familia for familia, n in contagens.items() if n > 1}
    ids_repetidos = {id_ for id_, n in Counter(a.id for a in anotacoes).items() if n > 1}
    papeis_por_familia: dict[str, set[str]] = {}
    if finalidade == "corpus":
        for anotacao in anotacoes:
            papeis_por_familia.setdefault(anotacao.familia_id, set()).add(particoes[anotacao.id])

    for anotacao in anotacoes:
        if anotacao.id in ids_repetidos:
            erros.append({"id": anotacao.id, "motivo": "ID de anotação duplicado"})
            continue
        if finalidade == "corpus" and len(papeis_por_familia[anotacao.familia_id]) > 1:
            erros.append({"id": anotacao.id, "motivo": "família cruza partições"})
            continue
        if finalidade == "amostra_primaria" and anotacao.familia_id in familias_repetidas:
            erros.append({"id": anotacao.id, "motivo": "família com mais de uma unidade primária"})
            continue
        if anotacao.id in ids_com_erro:
            continue
        if finalidade == "amostra_primaria" and not anotacao.componentes:
            erros.append({"id": anotacao.id, "motivo": "sem componente-índice para avaliação primária"})
            continue
        revisao = por_id.get(anotacao.id)
        if revisao is None:
            pendentes.append({"id": anotacao.id, "motivo": "revisão ausente"})
            continue
        if finalidade == "corpus" and revisao.get("tipo_revisor") not in {"ia", "humano"}:
            pendentes.append({"id": anotacao.id, "motivo": "tipo de revisor não declarado"})
            continue
        if revisao.get("tipo_revisor") == "ia":
            if modo != "ia_exploratoria":
                pendentes.append({"id": anotacao.id, "motivo": "IA não substitui revisão humana"})
                continue
            sha = hashlib.sha256(anotacao.model_dump_json().encode()).hexdigest()
            if (not _texto(revisao.get("modelo_revisor")) or revisao.get("anotacao_sha256") != sha
                    or "decisao_humana" in revisao):
                erros.append({"id": anotacao.id, "motivo": "proveniência de revisão IA inválida"})
                continue
            if finalidade == "corpus":
                contextos = [revisao.get("contexto_autor"), revisao.get("contexto_revisor")]
                if any(not _texto(contexto) for contexto in contextos) or contextos[0].strip() == contextos[1].strip():
                    pendentes.append({"id": anotacao.id, "motivo": "contextos de autoria e revisão distintos são obrigatórios"})
                    continue
            if revisao.get("desacordo") is True:
                contextos = [revisao.get(c) for c in
                             ("contexto_autor", "contexto_revisor", "contexto_adjudicador")]
                if (any(not _texto(c) for c in contextos) or len({c.strip() for c in contextos}) != 3
                        or not _texto(revisao.get("resolucao"))
                        or not _texto(revisao.get("modelo_adjudicador"))):
                    pendentes.append({"id": anotacao.id,
                                      "motivo": "desacordo IA sem resolução e terceiro contexto distintos"})
                    continue
            # Reutiliza checagens de revisão sem falsificar o registro original.
            revisao = {**revisao, "decisao_humana": revisao.get("decisao_ia"),
                       "esclarecimento_revisado": revisao.get("esclarecimento_ia")}
        estado, decisao, motivo = _avaliar_revisao(anotacao, revisao)
        if estado == "aprovado":
            revisoes_cadeia.append(anotacao.id)
            if finalidade == "amostra_primaria" and anotacao.componentes:
                elegiveis_primarios.append(anotacao.id)
            if revisao.get("tipo_revisor") == "ia":
                exploratorios.append(anotacao.id)
            else:
                aprovados.append((anotacao.id, anotacao.familia_id, decisao))
        elif estado == "pendente":
            pendentes.append({"id": anotacao.id, "motivo": motivo})
        else:
            erros.append({"id": anotacao.id, "motivo": motivo})

    por_familia: dict[str, list[tuple[str, str, str | None]]] = {}
    for registro in aprovados:
        por_familia.setdefault(registro[1], []).append(registro)

    aprovados_finais = []
    for familia, registros in por_familia.items():
        if finalidade == "amostra_primaria" and len(registros) > 1:
            erros.extend(
                {"id": id_, "motivo": f"família {familia} tem mais de uma unidade primária"}
                for id_, _, _ in registros
            )
            continue
        aprovados_finais.extend(registros)

    familias_por_decisao = dict.fromkeys(DECISOES, 0)
    for _, _, decisao in aprovados_finais:
        if finalidade == "amostra_primaria" and decisao is not None:
            familias_por_decisao[decisao] += 1

    return {
        "aprovados": [id_ for id_, _, _ in aprovados_finais],
        "exploratorios": exploratorios,
        "pendentes": pendentes,
        "erros": erros,
        "familias_por_decisao": familias_por_decisao,
        "revisoes_cadeia": revisoes_cadeia,
        "elegiveis_primarios": elegiveis_primarios,
    }


def _caminho_seguro(base: Path, caminho: str) -> Path:
    if not _texto(caminho):
        raise ValueError("caminho do manifesto vazio")
    relativo = Path(caminho)
    if relativo.is_absolute() or any(parte == ".." for parte in relativo.parts):
        raise ValueError(f"caminho fora da base: {caminho}")
    base_resolvida = base.resolve()
    destino = base_resolvida / relativo
    resolvido = destino.resolve()
    if base_resolvida not in resolvido.parents:
        raise ValueError(f"caminho resolve para fora da base: {caminho}")
    if destino.is_symlink() and base_resolvida not in destino.resolve().parents:
        raise ValueError(f"symlink externo: {caminho}")
    if not destino.is_file():
        raise ValueError(f"arquivo inexistente: {caminho}")
    return destino


def _validar_sha256(valor) -> str:
    if not isinstance(valor, str) or len(valor) != 64 or any(
        caractere not in "0123456789abcdef" for caractere in valor
    ):
        raise ValueError("SHA-256 do manifesto inválido")
    return valor


def verificar_manifesto(
    base: Path, manifesto: dict, *, papel: Literal["treino", "desenvolvimento", "confirmatorio"],
) -> list[Path]:
    """Verifica hashes, caminhos e separação de famílias antes de carregar dados."""
    if papel not in PAPEIS:
        raise ValueError(f"papel inválido: {papel}")
    if not isinstance(manifesto, dict):
        raise ValueError("manifesto deve ser objeto")
    arquivos = manifesto.get("arquivos")
    if not isinstance(arquivos, list) or not arquivos:
        raise ValueError("manifesto sem arquivos")

    papeis_por_familia: dict[str, set[str]] = {}
    ids_vistos: set[str] = set()
    selecionados: list[dict] = []

    for entrada in arquivos:
        if not isinstance(entrada, dict):
            raise ValueError("entrada de manifesto inválida")
        papel_entrada = entrada.get("papel")
        if papel_entrada not in PAPEIS:
            raise ValueError(f"papel de arquivo inválido: {papel_entrada}")

        ids = entrada.get("ids")
        familias = entrada.get("familias")
        if not isinstance(ids, list) or not ids or any(not _texto(id_) for id_ in ids):
            raise ValueError("IDs inválidos no manifesto")
        if not isinstance(familias, list) or not familias or any(not _texto(f) for f in familias):
            raise ValueError("famílias inválidas no manifesto")
        if len(set(ids)) != len(ids) or len(set(familias)) != len(familias):
            raise ValueError("IDs ou famílias duplicados")

        for id_ in ids:
            if id_ in ids_vistos:
                raise ValueError(f"ID repetido entre arquivos: {id_}")
            ids_vistos.add(id_)
        for familia in familias:
            papeis_por_familia.setdefault(familia, set()).add(papel_entrada)

        if papel_entrada == papel:
            selecionados.append(entrada)

    for familia, papeis in papeis_por_familia.items():
        if len(papeis) > 1:
            raise ValueError(f"família {familia} cruza papéis: {sorted(papeis)}")
    if not selecionados:
        raise ValueError(f"nenhum arquivo para o papel solicitado: {papel}")
    caminhos = []
    for entrada in selecionados:
        destino = _caminho_seguro(base, entrada.get("caminho"))
        sha = _validar_sha256(entrada.get("sha256"))
        if hashlib.sha256(destino.read_bytes()).hexdigest() != sha:
            raise ValueError(f"SHA-256 divergente: {destino}")
        caminhos.append(destino)
    return caminhos
