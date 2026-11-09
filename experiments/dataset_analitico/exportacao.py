"""Entrada permitida e alvo semântico comum aos exportadores offline."""
import json
from typing import Literal

from pydantic import Field, JsonValue, field_validator, model_validator

from .contratos import Exemplo, Fechado, Interpretacao

ALVO_CAMPOS = (
    "decisao", "interpretacao", "alternativas", "lacunas", "esclarecimento", "razao_limitacao",
)
Decisao = Exemplo.model_fields["decisao"].annotation
RazaoLimitacao = Exemplo.model_fields["razao_limitacao"].annotation


class Politica(Fechado):
    id: Literal["sivep_nlu_piloto_02"]
    texto: str = Field(min_length=1)

    @field_validator("texto")
    @classmethod
    def nao_vazio(cls, texto: str) -> str:
        if not texto.strip():
            raise ValueError("política vazia")
        return texto


class Entrada(Fechado):
    pergunta: str
    contexto: list[str]
    politica: Politica


class AlvoSemantico(Fechado):
    decisao: Decisao
    interpretacao: Interpretacao | None = None
    alternativas: list[Interpretacao] = Field(default_factory=list)
    lacunas: list[str] = Field(default_factory=list)
    esclarecimento: str | None = None
    razao_limitacao: RazaoLimitacao = None

    @model_validator(mode="after")
    def validar_decisao(self):
        # Reutiliza o contrato, com metadados sintéticos que nunca são exportados.
        Exemplo.model_validate({
            "id": "validacao", "familia_id": "validacao", "pergunta": "validacao",
            "categoria": "contagem_filtros", "evidencia_ids": ["validacao"],
            "motivo": "validacao", **self.model_dump(mode="json"),
        })
        return self


def json_canonico(valor: JsonValue) -> str:
    return json.dumps(valor, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def construir_entrada(exemplo: Exemplo, politica: Politica) -> Entrada:
    if exemplo.politica_id != politica.id:
        raise ValueError("política não corresponde ao exemplo")
    return Entrada(pergunta=exemplo.pergunta, contexto=list(exemplo.contexto), politica=politica)


def construir_alvo(exemplo: Exemplo) -> AlvoSemantico:
    return AlvoSemantico.model_validate({campo: getattr(exemplo, campo) for campo in ALVO_CAMPOS})


def exportar_generativo(exemplo: Exemplo, politica: Politica) -> dict[str, JsonValue]:
    return {
        "id": exemplo.id,
        "entrada": construir_entrada(exemplo, politica).model_dump(mode="json"),
        "alvo_json": json_canonico(construir_alvo(exemplo).model_dump(mode="json")),
    }
