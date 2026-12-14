"""Alinhador determinístico de marcadores inline ``[[cN|...]]`` com offsets Unicode code points (NFC)."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from epidemai.nlu.canon_trecho_nlu import trecho_canonico
from .saneamento_bordas import trecho_saneado_v6
from epidemai.nlu.contrato_nlu_unificado import (
    AnotacaoNLU,
    ComponenteNLU,
    EntradaNLU,
    Trecho,
    decisoes_para_versao,
)
from epidemai.nlu.grafos_nlu import ordenar_dependencias

DECISOES_K5 = decisoes_para_versao("2.0.0")
_RE_COMP_ID = re.compile(r"^c\d+$")


class MotivoRejeicaoAlinhador(StrEnum):
    """Códigos tipados de rejeição para telemetria e piloto da Fase 1."""

    NORMALIZACAO_NFC_INVALIDA = "NORMALIZACAO_NFC_INVALIDA"
    MARCADOR_MALFORMADO = "MARCADOR_MALFORMADO"
    SPAN_VAZIO = "SPAN_VAZIO"
    OFFSET_DESALINHADO = "OFFSET_DESALINHADO"
    FRONTEIRA_NAO_SANEADA = "FRONTEIRA_NAO_SANEADA"
    DEPENDENCIA_INVALIDA = "DEPENDENCIA_INVALIDA"
    DECISAO_INVALIDA = "DECISAO_INVALIDA"
    ESCLARECIMENTO_INVALIDO = "ESCLARECIMENTO_INVALIDO"


class _ErroAlinhador(Exception):
    def __init__(self, motivo: MotivoRejeicaoAlinhador, detalhe: str) -> None:
        super().__init__(detalhe)
        self.motivo = motivo
        self.detalhe = detalhe


@dataclass(frozen=True)
class SpecComponenteBlueprint:
    """Especificação alvo de um componente a ser ancorado por marcador inline."""

    id: str
    decisao: str
    depende_de: tuple[str, ...] = ()
    fonte_esperada: str | None = None


@dataclass(frozen=True)
class ResultadoAlinhamentoV7:
    """Resultado completo da tentativa de alinhamento inline -> ``AnotacaoNLU``."""

    aprovado: bool
    anotacao: AnotacaoNLU | None
    motivo_rejeicao: MotivoRejeicaoAlinhador | None
    detalhe_rejeicao: str | None


def _parsear_texto_marcado(
    texto_marcado: str,
    *,
    fonte: str,
    exigir_nfc_entrada: bool = True,
) -> tuple[str, dict[str, Trecho]]:
    if not isinstance(texto_marcado, str) or not texto_marcado.strip():
        raise _ErroAlinhador(MotivoRejeicaoAlinhador.SPAN_VAZIO, f"texto marcado vazio em {fonte}")
    if exigir_nfc_entrada and not unicodedata.is_normalized("NFC", texto_marcado):
        raise _ErroAlinhador(MotivoRejeicaoAlinhador.NORMALIZACAO_NFC_INVALIDA, f"entrada fora de NFC em {fonte}")

    partes_limpas: list[str] = []
    trechos: dict[str, Trecho] = {}
    offset_limpo = 0
    cursor = 0
    n = len(texto_marcado)

    while cursor < n:
        abre = texto_marcado.find("[[", cursor)
        fecha_solta = texto_marcado.find("]]", cursor)
        if fecha_solta != -1 and (abre == -1 or fecha_solta < abre):
            raise _ErroAlinhador(MotivoRejeicaoAlinhador.MARCADOR_MALFORMADO, f"marcador ']]' sem abertura em {fonte}")
        if abre == -1:
            resto = texto_marcado[cursor:]
            partes_limpas.append(resto)
            offset_limpo += len(resto)
            break

        prefixo = texto_marcado[cursor:abre]
        partes_limpas.append(prefixo)
        offset_limpo += len(prefixo)

        fecha = texto_marcado.find("]]", abre + 2)
        if fecha == -1:
            raise _ErroAlinhador(MotivoRejeicaoAlinhador.MARCADOR_MALFORMADO, f"marcador '[[' sem fechamento em {fonte}")
        interno = texto_marcado[abre + 2 : fecha]
        if "[[" in interno or "|" not in interno:
            raise _ErroAlinhador(MotivoRejeicaoAlinhador.MARCADOR_MALFORMADO, f"marcador inválido em {fonte}: {interno!r}")

        comp_id, span_txt = interno.split("|", 1)
        if not _RE_COMP_ID.fullmatch(comp_id):
            raise _ErroAlinhador(MotivoRejeicaoAlinhador.MARCADOR_MALFORMADO, f"id de componente inválido: {comp_id!r}")
        if comp_id in trechos:
            raise _ErroAlinhador(MotivoRejeicaoAlinhador.MARCADOR_MALFORMADO, f"marcador duplicado: {comp_id}")
        if not span_txt.strip():
            raise _ErroAlinhador(MotivoRejeicaoAlinhador.SPAN_VAZIO, f"span vazio em {comp_id}")

        inicio = offset_limpo
        fim = inicio + len(span_txt)
        partes_limpas.append(span_txt)
        offset_limpo = fim
        trechos[comp_id] = Trecho(fonte=fonte, inicio=inicio, fim=fim, texto=span_txt)
        cursor = fecha + 2

    texto_limpo = "".join(partes_limpas)
    if not unicodedata.is_normalized("NFC", texto_limpo):
        raise _ErroAlinhador(MotivoRejeicaoAlinhador.NORMALIZACAO_NFC_INVALIDA, f"texto limpo fora de NFC em {fonte}")
    for comp_id, trecho in trechos.items():
        if texto_limpo[trecho.inicio : trecho.fim] != trecho.texto:
            raise _ErroAlinhador(MotivoRejeicaoAlinhador.OFFSET_DESALINHADO, f"offset divergente em {comp_id}")
    return texto_limpo, trechos


def _ordem_discurso(trecho: Trecho) -> tuple[int, int, int, int]:
    if trecho.fonte.startswith("historico:"):
        return 0, int(trecho.fonte.split(":", 1)[1]), trecho.inicio, trecho.fim
    return 1, 0, trecho.inicio, trecho.fim


def _validar_canon_e_saneamento(entrada: EntradaNLU, componentes: list[ComponenteNLU]) -> None:
    ordenados = sorted(componentes, key=lambda c: _ordem_discurso(c.trecho))
    prev_por_fonte: dict[str, int] = {}
    for comp in ordenados:
        if not trecho_canonico(entrada, comp.trecho):
            raise _ErroAlinhador(
                MotivoRejeicaoAlinhador.FRONTEIRA_NAO_SANEADA,
                f"trecho não canônico em {comp.id}: {comp.trecho.texto!r}",
            )
        prev_fim = prev_por_fonte.get(comp.trecho.fonte, 0)
        if not trecho_saneado_v6(entrada, comp.trecho, prev_fim):
            raise _ErroAlinhador(
                MotivoRejeicaoAlinhador.FRONTEIRA_NAO_SANEADA,
                f"trecho não saneado em {comp.id}: {comp.trecho.texto!r}",
            )
        prev_por_fonte[comp.trecho.fonte] = comp.trecho.fim


def _montar_componentes(
    trechos_encontrados: dict[str, Trecho],
    especificacoes: list[SpecComponenteBlueprint],
) -> list[ComponenteNLU]:
    esperados = {spec.id: spec for spec in especificacoes}
    faltantes = sorted(set(esperados) - set(trechos_encontrados))
    if faltantes:
        raise _ErroAlinhador(MotivoRejeicaoAlinhador.SPAN_VAZIO, f"marcadores ausentes: {faltantes}")
    extras = sorted(set(trechos_encontrados) - set(esperados))
    if extras:
        raise _ErroAlinhador(MotivoRejeicaoAlinhador.MARCADOR_MALFORMADO, f"marcadores inesperados: {extras}")

    componentes: list[ComponenteNLU] = []
    for spec in especificacoes:
        if spec.decisao not in DECISOES_K5:
            raise _ErroAlinhador(MotivoRejeicaoAlinhador.DECISAO_INVALIDA, f"decisão inválida: {spec.decisao!r}")
        trecho = trechos_encontrados[spec.id]
        if spec.fonte_esperada is not None and trecho.fonte != spec.fonte_esperada:
            raise _ErroAlinhador(
                MotivoRejeicaoAlinhador.OFFSET_DESALINHADO,
                f"componente {spec.id} esperado em {spec.fonte_esperada}, encontrado em {trecho.fonte}",
            )
        for dep in spec.depende_de:
            if dep == spec.id or dep not in esperados:
                raise _ErroAlinhador(MotivoRejeicaoAlinhador.DEPENDENCIA_INVALIDA, f"dependência inválida {dep!r} em {spec.id}")
        componentes.append(
            ComponenteNLU(
                id=spec.id,
                trecho=trecho,
                decisao=spec.decisao,
                depende_de=list(spec.depende_de),
            ),
        )

    try:
        ordenar_dependencias({c.id: c.depende_de for c in componentes})
    except ValueError as exc:
        raise _ErroAlinhador(MotivoRejeicaoAlinhador.DEPENDENCIA_INVALIDA, str(exc)) from exc
    return componentes


def alinhar_marcadores_inline(
    *,
    item_id: str,
    familia_id: str,
    pergunta_marcada: str,
    especificacoes: list[SpecComponenteBlueprint],
    historico_marcado: list[str] | None = None,
    esclarecimento: str | None = None,
    exigir_nfc_entrada: bool = True,
) -> ResultadoAlinhamentoV7:
    """Converte saída textual com ``[[cN|...]]`` em ``AnotacaoNLU`` K5 estrita ou telemetria tipada."""
    try:
        trechos_totais: dict[str, Trecho] = {}
        hist_limpo: list[str] = []
        for idx, turno_m in enumerate(historico_marcado or []):
            fonte_h = f"historico:{idx}"
            txt_h, tr_h = _parsear_texto_marcado(turno_m, fonte=fonte_h, exigir_nfc_entrada=exigir_nfc_entrada)
            if tr_h:
                raise _ErroAlinhador(
                    MotivoRejeicaoAlinhador.OFFSET_DESALINHADO,
                    f"marcadores inline não são permitidos no histórico na versão 2.0.0 ({fonte_h})",
                )
            hist_limpo.append(txt_h)

        perg_limpa, tr_p = _parsear_texto_marcado(
            pergunta_marcada, fonte="pergunta", exigir_nfc_entrada=exigir_nfc_entrada,
        )
        dups_p = set(trechos_totais) & set(tr_p)
        if dups_p:
            raise _ErroAlinhador(MotivoRejeicaoAlinhador.MARCADOR_MALFORMADO, f"marcador duplicado: {sorted(dups_p)}")
        trechos_totais.update(tr_p)
        entrada = EntradaNLU(pergunta=perg_limpa, historico=hist_limpo)

        if not especificacoes:
            if trechos_totais:
                raise _ErroAlinhador(MotivoRejeicaoAlinhador.MARCADOR_MALFORMADO, "item global não deve conter marcadores inline")
            if not isinstance(esclarecimento, str) or not esclarecimento.strip():
                raise _ErroAlinhador(MotivoRejeicaoAlinhador.ESCLARECIMENTO_INVALIDO, "esclarecimento textual obrigatório para item global")
            esc_nfc = unicodedata.normalize("NFC", esclarecimento) if not exigir_nfc_entrada else esclarecimento
            if not unicodedata.is_normalized("NFC", esc_nfc):
                raise _ErroAlinhador(MotivoRejeicaoAlinhador.NORMALIZACAO_NFC_INVALIDA, "esclarecimento fora de NFC")
            anot = AnotacaoNLU(versao="2.0.0", id=item_id, familia_id=familia_id, entrada=entrada, componentes=[], esclarecimento=esc_nfc)
            return ResultadoAlinhamentoV7(True, anot, None, None)

        if esclarecimento is not None:
            raise _ErroAlinhador(MotivoRejeicaoAlinhador.ESCLARECIMENTO_INVALIDO, "item representável não aceita esclarecimento")

        componentes = _montar_componentes(trechos_totais, especificacoes)
        _validar_canon_e_saneamento(entrada, componentes)
        anot = AnotacaoNLU(versao="2.0.0", id=item_id, familia_id=familia_id, entrada=entrada, componentes=componentes, esclarecimento=None)
        return ResultadoAlinhamentoV7(True, anot, None, None)
    except _ErroAlinhador as exc:
        return ResultadoAlinhamentoV7(False, None, exc.motivo, exc.detalhe)
    except Exception as exc:
        return ResultadoAlinhamentoV7(False, None, MotivoRejeicaoAlinhador.ESCLARECIMENTO_INVALIDO, str(exc))


def resumir_telemetria_alinhador(resultados: list[ResultadoAlinhamentoV7]) -> dict[str, Any]:
    """Sumariza taxa de rejeição e contagem por código tipado do alinhador."""
    total = len(resultados)
    aprovados = sum(1 for r in resultados if r.aprovado)
    rejeitados = total - aprovados
    motivos = Counter(str(r.motivo_rejeicao.value) for r in resultados if not r.aprovado and r.motivo_rejeicao is not None)
    return {
        "total": total,
        "aprovados": aprovados,
        "rejeitados": rejeitados,
        "taxa_rejeicao": (rejeitados / total) if total > 0 else 0.0,
        "por_motivo": dict(sorted(motivos.items())),
    }
