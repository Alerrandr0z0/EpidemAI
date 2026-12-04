"""Schema estrito para o benchmark ponta a ponta de 180 casos do Caminho B."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

Estrato = Literal[
    "E1_documental",
    "E2_executavel",
    "E3_clarificar",
    "E4_fora_catalogo",
    "E5_epistemico_nr",
    "E6_fora_escopo",
]

RotaEsperada = Literal["RAG", "CONFIRMAR", "CLARIFICAR", "NAO_RESPONDIVEL", "FORA_ESCOPO"]

SubtipoE4 = Literal[
    "filtro_extra",
    "negacao",
    "metrica_derivada",
    "comparacao_multiplos",
    "variavel_inedita",
]

DecisaoNLU = Literal["documental", "executar", "clarificar", "nao_respondível", "fora_escopo"]

CatalogoId = Literal["cat_srag_minimo", "cat_multi_vigilancia"]


class CasoBenchmark(BaseModel):
    """Caso unitário do benchmark ponta a ponta da Etapa 0."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    familia_id: str
    estrato: Estrato
    catalogo_id: CatalogoId
    pergunta: str
    estilo: Literal["formal", "coloquial", "telegrafico", "indireto"]
    rota_esperada: RotaEsperada
    decisao_nlu_caminho_b: DecisaoNLU
    operacao_esperada: str | None = None
    argumentos_esperados: dict[str, str | int | float | bool] = {}
    subtipo_e4: SubtipoE4 | None = None
    menciona_escopo_fixo: bool = False
    justificativa: str

    @field_validator("id", "familia_id", "pergunta", "justificativa")
    @classmethod
    def _nao_vazio(cls, valor: str) -> str:
        if not valor.strip():
            raise ValueError("campo textual obrigatório não pode ser vazio")
        return valor

    @model_validator(mode="after")
    def _validar_consistencia(self) -> CasoBenchmark:
        esperado_por_estrato: dict[Estrato, tuple[RotaEsperada, DecisaoNLU]] = {
            "E1_documental": ("RAG", "documental"),
            "E2_executavel": ("CONFIRMAR", "executar"),
            "E3_clarificar": ("CLARIFICAR", "clarificar"),
            "E4_fora_catalogo": ("NAO_RESPONDIVEL", "executar"),
            "E5_epistemico_nr": ("NAO_RESPONDIVEL", "nao_respondível"),
            "E6_fora_escopo": ("FORA_ESCOPO", "fora_escopo"),
        }
        rota_esp, dec_esp = esperado_por_estrato[self.estrato]
        if self.rota_esperada != rota_esp or self.decisao_nlu_caminho_b != dec_esp:
            raise ValueError(
                f"estrato {self.estrato} exige rota={rota_esp} e decisao={dec_esp}; "
                f"recebido rota={self.rota_esperada}, decisao={self.decisao_nlu_caminho_b}"
            )
        if self.estrato == "E2_executavel":
            if not self.operacao_esperada or not self.argumentos_esperados:
                raise ValueError("E2_executavel exige operacao_esperada e argumentos_esperados")
        elif self.operacao_esperada is not None or self.argumentos_esperados:
            raise ValueError(f"{self.estrato} não deve preencher operacao_esperada/argumentos_esperados")

        if self.estrato == "E4_fora_catalogo":
            if self.subtipo_e4 is None:
                raise ValueError("E4_fora_catalogo exige subtipo_e4")
        elif self.subtipo_e4 is not None:
            raise ValueError("subtipo_e4 só é permitido em E4_fora_catalogo")
        return self
