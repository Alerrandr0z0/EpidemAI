"""Sorteio reprodutível de estratos da população sintética.

Estrato não é unidade independente: a amostragem de famílias e a estimativa
ficam em módulos próprios. Nada aqui lê corpus, rede ou arquivos.
"""

from __future__ import annotations

import math
import platform
import random

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

TOLERANCIA_MASSA = 1e-12


class Fechado(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Estrato(Fechado):
    id: str
    probabilidade: float

    @field_validator("id")
    @classmethod
    def id_nao_vazio(cls, valor: str) -> str:
        if not valor.strip():
            raise ValueError("id do estrato não pode ser vazio")
        return valor

    @field_validator("probabilidade")
    @classmethod
    def probabilidade_valida(cls, valor: float) -> float:
        if not math.isfinite(valor) or not 0 < valor <= 1:
            raise ValueError("probabilidade deve ser finita e estar em (0, 1]")
        return valor


class PlanoPopulacao(Fechado):
    versao: str
    estratos: list[Estrato]
    gerador_id: str
    gerador_sha256: str
    semente: int
    orcamento_tokens: int
    aprovado_por: str | None

    @field_validator("versao", "gerador_id")
    @classmethod
    def texto_nao_vazio(cls, valor: str) -> str:
        if not valor.strip():
            raise ValueError("campo não pode ser vazio")
        return valor

    @field_validator("gerador_sha256")
    @classmethod
    def sha256_valido(cls, valor: str) -> str:
        if len(valor) != 64 or any(c not in "0123456789abcdef" for c in valor):
            raise ValueError("SHA-256 do gerador deve ter 64 dígitos hexadecimais minúsculos")
        return valor

    @field_validator("semente")
    @classmethod
    def semente_valida(cls, valor: int) -> int:
        if isinstance(valor, bool) or not isinstance(valor, int) or valor < 0:
            raise ValueError("semente deve ser inteiro não negativo")
        return valor

    @field_validator("orcamento_tokens")
    @classmethod
    def orcamento_valido(cls, valor: int) -> int:
        if isinstance(valor, bool) or not isinstance(valor, int) or valor <= 0:
            raise ValueError("orçamento de tokens deve ser inteiro positivo")
        return valor

    @field_validator("aprovado_por")
    @classmethod
    def aprovador_nao_vazio(cls, valor: str | None) -> str | None:
        if valor is not None and not valor.strip():
            raise ValueError("aprovador, se informado, não pode ser vazio")
        return valor

    @model_validator(mode="after")
    def massa_e_ids(self):
        ids = [estrato.id for estrato in self.estratos]
        if not ids:
            raise ValueError("plano exige ao menos um estrato")
        if len(set(ids)) != len(ids):
            raise ValueError("IDs de estratos duplicados")
        massa = sum(estrato.probabilidade for estrato in self.estratos)
        if not math.isclose(massa, 1.0, rel_tol=0.0, abs_tol=TOLERANCIA_MASSA):
            raise ValueError("probabilidades dos estratos devem somar 1")
        return self


def _validar_n(n: int) -> None:
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("n deve ser inteiro positivo")


def sortear_estratos(plano: PlanoPopulacao, n: int) -> list[str]:
    """Sorteia ``n`` estratos com reposição usando um RNG local.

    O sorteio exige aprovação humana explícita registrada no plano. A mesma
    configuração e semente produzem a mesma sequência sem tocar no RNG global.
    """
    _validar_n(n)
    plano = PlanoPopulacao.model_validate(plano.model_dump())
    if plano.aprovado_por is None:
        raise ValueError("plano sem aprovação humana não pode ser sorteado")
    rng = random.Random(plano.semente)
    return rng.choices(
        [estrato.id for estrato in plano.estratos],
        weights=[estrato.probabilidade for estrato in plano.estratos],
        k=n,
    )


def registrar_sorteio(plano: PlanoPopulacao, n: int) -> dict:
    """Registra a trilha mínima do sorteio, além da semente."""
    return {
        "versao_python": platform.python_version(),
        "plano_versao": plano.versao,
        "gerador_id": plano.gerador_id,
        "gerador_sha256": plano.gerador_sha256,
        "semente": plano.semente,
        "n": n,
        "estratos": sortear_estratos(plano, n),
    }
