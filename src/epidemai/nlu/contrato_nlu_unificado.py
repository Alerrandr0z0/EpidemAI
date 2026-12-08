"""Contrato experimental versionado de anotação NLU unificada.

Coordenadas são pontos de código Python sobre o texto original. Componentes
desta versão são contíguos, não sobrepostos e ancorados na pergunta; o
histórico é contexto permitido, não justificativa rotulada.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from .grafos_nlu import ordenar_dependencias

DECISOES = ("executar", "clarificar", "fora_escopo", "nao_respondível")
_FONTE = re.compile(r"^(pergunta|historico:\d+)$")
_RE_DIGITOS_DATA_ANO = re.compile(
    r"\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{4}|(?:19|20)\d{2})\b"
)
_RE_BLOCO_DIGITOS = re.compile(r"\d+")


def decisoes_para_versao(versao: str = "1.0.0") -> tuple[str, ...]:
    """Ordem imutável das colunas de decisão de cada contrato suportado."""
    if versao == "1.0.0":
        return DECISOES
    if versao == "2.0.0":
        return DECISOES + ("documental",)
    raise ValueError(f"versão de contrato NLU não suportada: {versao}")


class Fechado(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class EntradaNLU(Fechado):
    pergunta: str
    historico: list[str]

    @field_validator("pergunta")
    @classmethod
    def pergunta_nao_vazia(cls, valor: str) -> str:
        if not valor.strip():
            raise ValueError("pergunta não pode ser vazia")
        return valor

    @field_validator("historico")
    @classmethod
    def historico_nao_vazio(cls, valor: list[str]) -> list[str]:
        if any(not turno.strip() for turno in valor):
            raise ValueError("turno de histórico não pode ser vazio")
        return valor


class Trecho(Fechado):
    fonte: str
    inicio: int
    fim: int
    texto: str

    @field_validator("fonte")
    @classmethod
    def fonte_valida(cls, valor: str) -> str:
        if not _FONTE.fullmatch(valor):
            raise ValueError("fonte deve ser 'pergunta' ou 'historico:<índice>'")
        return valor

    @field_validator("inicio", "fim")
    @classmethod
    def indice_nao_negativo(cls, valor: int) -> int:
        if isinstance(valor, bool) or not isinstance(valor, int):
            raise ValueError("índice deve ser inteiro")
        if valor < 0:
            raise ValueError("índice não pode ser negativo")
        return valor

    @field_validator("texto")
    @classmethod
    def texto_nao_vazio(cls, valor: str) -> str:
        if not valor.strip():
            raise ValueError("texto do trecho não pode ser vazio")
        return valor

    @model_validator(mode="after")
    def intervalo_valido(self):
        if self.fim <= self.inicio:
            raise ValueError("fim deve ser maior que início")
        return self


class ComponenteNLU(Fechado):
    id: str
    trecho: Trecho
    decisao: Literal["executar", "clarificar", "fora_escopo", "nao_respondível", "documental"]
    depende_de: list[str]

    @field_validator("id")
    @classmethod
    def id_nao_vazio(cls, valor: str) -> str:
        if not valor.strip():
            raise ValueError("id do componente não pode ser vazio")
        return valor

    @field_validator("depende_de")
    @classmethod
    def dependencias_validas(cls, valor: list[str]) -> list[str]:
        if any(not dependencia.strip() for dependencia in valor):
            raise ValueError("dependência não pode ser vazia")
        if len(set(valor)) != len(valor):
            raise ValueError("dependências duplicadas")
        return valor


class AnotacaoNLU(Fechado):
    versao: Literal["1.0.0", "2.0.0"]
    id: str
    familia_id: str
    entrada: EntradaNLU
    componentes: list[ComponenteNLU]
    esclarecimento: str | None

    @field_validator("id", "familia_id")
    @classmethod
    def identificador_nao_vazio(cls, valor: str) -> str:
        if not valor.strip():
            raise ValueError("identificador não pode ser vazio")
        return valor

    @field_validator("esclarecimento")
    @classmethod
    def esclarecimento_nao_vazio(cls, valor: str | None) -> str | None:
        if valor is not None and not valor.strip():
            raise ValueError("esclarecimento, se informado, não pode ser vazio")
        return valor

    @model_validator(mode="after")
    def validar_estrutura(self):
        if bool(self.componentes) == (self.esclarecimento is not None):
            raise ValueError("componentes e esclarecimento são exclusivos e obrigatórios")

        ids = [componente.id for componente in self.componentes]
        if len(set(ids)) != len(ids):
            raise ValueError("IDs de componentes duplicados")

        fontes = {"pergunta": self.entrada.pergunta}
        fontes.update({f"historico:{i}": turno for i, turno in enumerate(self.entrada.historico)})

        spans = []
        for componente in self.componentes:
            if componente.decisao not in decisoes_para_versao(self.versao):
                raise ValueError(f"decisão {componente.decisao} incompatível com versão {self.versao}")
            trecho = componente.trecho
            if trecho.fonte != "pergunta":
                raise ValueError("componentes desta versão são ancorados na pergunta")
            fonte = fontes.get(trecho.fonte)
            if fonte is None:
                raise ValueError("fonte do trecho inexistente")
            if trecho.fim > len(fonte) or fonte[trecho.inicio:trecho.fim] != trecho.texto:
                raise ValueError(f"trecho não corresponde ao texto original: {componente.id}")
            spans.append((trecho.inicio, trecho.fim, componente.id))

        spans.sort()
        for anterior, atual in zip(spans, spans[1:], strict=False):
            if anterior[1] > atual[0]:
                raise ValueError("componentes sobrepostos")

        componentes = {componente.id: componente for componente in self.componentes}
        for componente in self.componentes:
            if componente.id in componente.depende_de:
                raise ValueError("componente não pode depender de si")
            for dependencia in componente.depende_de:
                if dependencia not in componentes:
                    raise ValueError(f"dependência inexistente: {dependencia}")

        ordenar_dependencias({id_: c.depende_de for id_, c in componentes.items()})
        return self


def validar_data_referencia(data_referencia: str | None) -> str | None:
    """Valida e normaliza uma data de referência ISO ``YYYY-MM-DD`` opcional."""
    if data_referencia is None:
        return None
    if not isinstance(data_referencia, str):
        raise ValueError("data_referencia deve ser string ISO YYYY-MM-DD")
    bruto = data_referencia.strip()
    if len(bruto) != 10:
        raise ValueError("data_referencia deve seguir o formato ISO YYYY-MM-DD")
    try:
        return date.fromisoformat(bruto).isoformat()
    except ValueError as exc:
        raise ValueError(f"data_referencia inválida (esperado ISO YYYY-MM-DD): {data_referencia!r}") from exc


def segmentos_entrada(
    entrada: EntradaNLU, data_referencia: str | None = None,
) -> list[tuple[str, str]]:
    """Monta segmentos ordenados para tokenização preservando compatibilidade histórica."""
    segmentos: list[tuple[str, str]] = []
    data_norm = validar_data_referencia(data_referencia)
    if data_norm is not None:
        segmentos.append(("data_referencia", f"[DATA_REF: {data_norm}]"))
    segmentos.extend((f"historico:{indice}", turno) for indice, turno in enumerate(entrada.historico))
    segmentos.append(("pergunta", entrada.pergunta))
    return segmentos


def intervalos_digitos_datas(texto: str) -> list[tuple[int, int]]:
    """Retorna intervalos ``(inicio, fim)`` de sequências de dígitos em anos/datas."""
    intervalos: list[tuple[int, int]] = []
    for m_data in _RE_DIGITOS_DATA_ANO.finditer(texto):
        base = m_data.start()
        for m_dig in _RE_BLOCO_DIGITOS.finditer(m_data.group()):
            intervalos.append((base + m_dig.start(), base + m_dig.end()))
    return intervalos


def _eh_digito_alvo(pos: int, intervalos: list[tuple[int, int]]) -> bool:
    return any(d_ini <= pos < d_fim for d_ini, d_fim in intervalos)


def _expandir_token_digitos(
    texto: str,
    tok_id: int,
    inicio: int,
    fim: int,
    intervalos: list[tuple[int, int]],
    codificar_trecho: Callable[[str], list[int]],
    cache_digitos: dict[str, int],
) -> list[tuple[int, tuple[int, int]]]:
    if not any(d_ini < fim and d_fim > inicio for d_ini, d_fim in intervalos):
        return [(tok_id, (inicio, fim))]
    saida: list[tuple[int, tuple[int, int]]] = []
    pos = inicio
    while pos < fim:
        if _eh_digito_alvo(pos, intervalos):
            ch = texto[pos]
            if ch not in cache_digitos:
                sub = codificar_trecho(ch)
                if not sub:
                    raise ValueError(f"dígito sem token: {ch!r}")
                cache_digitos[ch] = int(sub[0])
            saida.append((cache_digitos[ch], (pos, pos + 1)))
            pos += 1
        else:
            seg_ini = pos
            while pos < fim and not _eh_digito_alvo(pos, intervalos):
                pos += 1
            for sub_id in codificar_trecho(texto[seg_ini:pos]):
                saida.append((int(sub_id), (seg_ini, pos)))
    return saida


def expandir_digitos_datas(
    texto: str,
    ids: list[int],
    offsets: list[tuple[int, int]],
    codificar_trecho: Callable[[str], list[int]],
) -> tuple[list[int], list[tuple[int, int]]]:
    """Quebra dígitos de anos/datas em tokens unitários preservando offsets por caractere."""
    intervalos = intervalos_digitos_datas(texto)
    if not intervalos:
        return ids, offsets
    novos_ids: list[int] = []
    novos_offsets: list[tuple[int, int]] = []
    cache_digitos: dict[str, int] = {}
    for tok_id, (inicio, fim) in zip(ids, offsets, strict=True):
        for sub_id, sub_off in _expandir_token_digitos(
            texto, tok_id, inicio, fim, intervalos, codificar_trecho, cache_digitos
        ):
            novos_ids.append(sub_id)
            novos_offsets.append(sub_off)
    return novos_ids, novos_offsets


def validar_anotacao(anotacao: AnotacaoNLU) -> AnotacaoNLU:
    """Revalida a anotação e devolve uma cópia validada."""
    if not isinstance(anotacao, AnotacaoNLU):
        raise ValueError("anotação deve ser AnotacaoNLU")
    return AnotacaoNLU.model_validate(anotacao.model_dump())
