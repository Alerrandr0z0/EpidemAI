"""
CAMPOS ATIVOS DA SESSÃO CONVERSACIONAL (SRAG MOSSORÓ)
=====================================================
Modelos Pydantic para os filtros conversacionais acumulados e parseados.
São o estado ativo do diálogo antes da materialização em QuerySpec.
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from epidemai.vocabulario import (
    VALID_CLASSI_FIN,
    _ModeloFechado,
    canonical_bairro,
)


class Periodo(_ModeloFechado):
    de: dt.date
    ate: dt.date
    base: Literal["sintomas", "notificacao"] = "sintomas"

    @model_validator(mode="after")
    def _ordem(self) -> Periodo:
        if self.de > self.ate:
            raise ValueError("periodo.de deve ser menor ou igual a periodo.ate")
        return self


class Filtros(_ModeloFechado):
    anos_epi: list[int] = Field(default_factory=list)
    periodo: Periodo | None = None
    bairros: list[str] = Field(default_factory=list)
    classi_fin: list[int] = Field(default_factory=list)
    gravidade: list[Literal["uti", "internacao", "ventilacao"]] = Field(default_factory=list)
    sexo: Literal["M", "F", "I"] | None = None
    faixa_etaria: Literal["menor_2", "idoso_60_mais"] | None = None
    idade_anos: int | None = Field(default=None, ge=0, le=130)
    idade_min: int | None = Field(default=None, ge=0, le=130)
    idade_max: int | None = Field(default=None, ge=0, le=130)

    @field_validator("anos_epi")
    @classmethod
    def _valida_anos(cls, anos: list[int]) -> list[int]:
        if len(set(anos)) != len(anos):
            raise ValueError("anos_epi não pode conter duplicatas")
        for ano in anos:
            if not 2000 <= ano <= 2100:
                raise ValueError(f"ano_epi fora do intervalo plausível: {ano}")
        return anos

    @field_validator("bairros")
    @classmethod
    def _valida_bairros(cls, bairros: list[str]) -> list[str]:
        canonicos = [canonical_bairro(b) for b in bairros]
        if len(set(canonicos)) != len(canonicos):
            raise ValueError("bairros não pode conter duplicatas")
        return canonicos

    @field_validator("classi_fin")
    @classmethod
    def _valida_classi(cls, valores: list[int]) -> list[int]:
        if len(set(valores)) != len(valores):
            raise ValueError("classi_fin não pode conter duplicatas")
        invalidos = set(valores) - VALID_CLASSI_FIN
        if invalidos:
            raise ValueError(f"classi_fin inválido: {sorted(invalidos)}")
        return valores

    @field_validator("gravidade")
    @classmethod
    def _valida_gravidade(cls, valores: list[str]) -> list[str]:
        if len(set(valores)) != len(valores):
            raise ValueError("gravidade não pode conter duplicatas")
        return valores

    @field_validator("sexo", mode="before")
    @classmethod
    def _normaliza_sexo(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip().upper()
        return v

    @model_validator(mode="after")
    def _valida_idades_cruzadas(self) -> Filtros:
        if self.idade_min is not None and self.idade_max is not None:
            if self.idade_min > self.idade_max:
                raise ValueError("idade_min deve ser menor ou igual a idade_max")
        if self.idade_anos is not None and (self.idade_min is not None or self.idade_max is not None):
            raise ValueError("Não combine idade_anos com idade_min ou idade_max")
        return self


__all__ = ["Filtros", "Periodo"]
