"""Contrato mestre semântico; independente de tokenizador e modelo."""
from __future__ import annotations

from datetime import date
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator


class Fechado(BaseModel):
    model_config = ConfigDict(extra="forbid")


Campo = Literal[
    "data_notificacao", "data_inicio_sintomas", "municipio_notificacao",
    "municipio_residencia", "bairro_residencia", "sexo", "idade", "classificacao_final",
    "evolucao",
]

DOMINIOS = {
    "evolucao": {"cura", "obito", "obito_outras_causas", "ignorado"},
    "classificacao_final": {"srag_influenza", "srag_outro_virus", "srag_outro_agente", "srag_nao_especificado", "srag_covid19"},
    "sexo": {"masculino", "feminino", "ignorado"},
}


def validar_data(valor: str) -> str:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", valor):
        raise ValueError("data deve usar AAAA-MM-DD")
    date.fromisoformat(valor)
    return valor


class Atomo(Fechado):
    campo: Campo
    operador: Literal["eq", "ne", "in", "not_in", "gt", "ge", "lt", "le", "between", "is_null", "not_null", "informado"]
    valor: JsonValue = None
    unidade: Literal["dia", "mes", "ano"] | None = None

    @model_validator(mode="after")
    def validar_operando(self) -> Atomo:
        if self.campo != "idade" and self.unidade is not None:
            raise ValueError("unidade só é permitida para idade")
        if self.campo == "idade" and self.unidade is None:
            raise ValueError("idade exige unidade")
        if self.operador in {"is_null", "not_null", "informado"}:
            if self.valor is not None:
                raise ValueError("operador de nulidade não recebe valor")
            return self
        elif self.valor is None:
            raise ValueError("operador exige valor")
        if self.operador in {"in", "not_in", "between"}:
            if not isinstance(self.valor, list) or not self.valor:
                raise ValueError("operador exige lista não vazia")
            if self.operador == "between" and len(self.valor) != 2:
                raise ValueError("between exige dois limites")
        comparavel = self.campo == "idade" or self.campo.startswith("data_")
        if not comparavel and self.operador not in {"eq", "ne", "in", "not_in"}:
            raise ValueError("operador incompatível com campo categórico")
        lista = self.operador in {"in", "not_in", "between"}
        valores = self.valor if lista else [self.valor]
        for valor in valores:
            if self.campo == "idade":
                if type(valor) is not int or valor < 0:
                    raise ValueError("idade exige inteiro não negativo, não booleano")
            elif not isinstance(valor, str) or not valor.strip():
                raise ValueError("campo exige texto não vazio")
            elif self.campo in DOMINIOS and valor not in DOMINIOS[self.campo]:
                raise ValueError("valor fora do domínio documental")
            elif self.campo.startswith("data_"):
                validar_data(valor)
        if self.operador == "between" and valores[0] > valores[1]:
            raise ValueError("limites invertidos")
        return self


class Grupo(Fechado):
    logica: Literal["and", "or", "not"]
    itens: list[Atomo | Grupo] = Field(min_length=1)

    @model_validator(mode="after")
    def validar_negacao(self) -> Grupo:
        if self.logica == "not" and len(self.itens) != 1:
            raise ValueError("not exige um operando")
        return self


class Ordenacao(Fechado):
    campo: Campo | Literal["valor_metrica"]
    direcao: Literal["asc", "desc"]


class Tempo(Fechado):
    eixo: Literal["data_notificacao", "data_inicio_sintomas"]
    inicio: str | None = None
    fim: str | None = None
    granularidade: Literal["dia", "semana_epidemiologica", "mes", "ano"] | None = None
    inicio_inclusivo: bool = True
    fim_inclusivo: bool = True
    calendario: Literal["epidemiologico_ms"] | None = None

    @model_validator(mode="after")
    def validar_intervalo(self) -> Tempo:
        for valor in (self.inicio, self.fim):
            if valor is not None:
                validar_data(valor)
        if self.inicio and self.fim and self.inicio > self.fim:
            raise ValueError("período invertido")
        if self.inicio == self.fim and self.inicio and not (self.inicio_inclusivo and self.fim_inclusivo):
            raise ValueError("período vazio")
        if self.granularidade == "semana_epidemiologica" and self.calendario is None:
            raise ValueError("semana epidemiológica exige calendário")
        return self


class Coorte(Fechado):
    """Restrição adicional à coorte comum, nunca herdada da outra parcela."""
    filtros: Atomo | Grupo | None = None


class Interpretacao(Fechado):
    contrato_versao: Literal["0.2.0"] = "0.2.0"
    politica_id: Literal["sivep_nlu_piloto_02"] = "sivep_nlu_piloto_02"
    escopo: Literal["registros_srag"]
    metrica: Literal["contagem", "proporcao", "comparacao_contagens"]
    populacao: str | None = None
    filtros: Atomo | Grupo | None = None
    tempo: Tempo | None = None
    agrupamentos: list[Campo] = Field(default_factory=list)
    ordenacao: list[Ordenacao] = Field(default_factory=list)
    limite: Annotated[int, Field(strict=True, gt=0)] | None = None
    numerador: Coorte | None = None
    denominador: Coorte | None = None
    unidade: Literal["registros", "fracao", "percentual"] = "registros"
    politica_ignorados: Literal["manter_separados", "excluir"] = "manter_separados"
    politica_ausentes: Literal["manter_separados", "excluir"] = "manter_separados"
    politica_empates: Literal["incluir_todos_no_limite"] = "incluir_todos_no_limite"

    @model_validator(mode="after")
    def validar_proporcao(self) -> Interpretacao:
        if self.metrica == "proporcao":
            if self.numerador is None or self.denominador is None:
                raise ValueError("proporção exige coortes de numerador e denominador explícitas")
            if self.unidade not in {"fracao", "percentual"}:
                raise ValueError("proporção exige unidade fracao ou percentual")
        elif self.numerador is not None or self.denominador is not None or self.unidade != "registros":
            raise ValueError("contagem não permite coortes de proporção ou unidade de razão")
        return self


class Fonte(Fechado):
    id: str
    arquivo: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    titulo: str
    edicao: str
    paginas_pdf: int = Field(gt=0)
    secoes_relevantes: list[str]
    condicoes_uso: str


class Evidencia(Fechado):
    id: str
    fonte_id: str
    pagina_inicio: int
    pagina_fim: int
    secao: str
    trecho: str = Field(min_length=1)
    conceito: str
    conferencia: Literal["pendente", "conferida"]
    metodo: Literal["texto", "visual"]
    observacao: str


class Familia(Fechado):
    id: str
    cenario: str
    particao: Literal["treino", "desenvolvimento", "teste"]


class Span(Fechado):
    inicio: int
    fim: int
    texto: str
    campo: Campo | Literal["metrica", "limite", "ordenacao", "periodo", "denominador", "escopo", "territorio_nao_resolvido"]


class OrigemContextual(Fechado):
    campo: Campo
    turno_contexto: int = Field(ge=1)
    texto: str = Field(min_length=1)
    valor: JsonValue


class Disponibilidade(Fechado):
    estado: Literal["verificada", "nao_verificada", "indisponivel"] = "nao_verificada"
    referencia: str | None = None

    @model_validator(mode="after")
    def exigir_referencia(self) -> Disponibilidade:
        if self.estado != "nao_verificada" and not self.referencia:
            raise ValueError("disponibilidade exige referência")
        return self


class Revisao(Fechado):
    estado: Literal["rascunho", "conferido_documentalmente", "adjudicado_especialista"] = "rascunho"
    responsavel: str | None = None
    metodo: str | None = None

    @model_validator(mode="after")
    def exigir_autoria(self) -> Revisao:
        if self.estado != "rascunho" and (not self.responsavel or not self.metodo):
            raise ValueError("revisão exige responsável e método")
        return self


class Exemplo(Fechado):
    contrato_versao: Literal["0.2.0"] = "0.2.0"
    politica_id: Literal["sivep_nlu_piloto_02"] = "sivep_nlu_piloto_02"
    id: str
    familia_id: str
    conversa_id: str | None = None
    turno: int | None = None
    pergunta: str = Field(min_length=1)
    contexto: list[str] = Field(default_factory=list)
    tipo_contexto: Literal["historico_usuario"] = "historico_usuario"
    origens_contextuais: list[OrigemContextual] = Field(default_factory=list)
    categoria: Literal["contagem_filtros", "estratificacao_ordenacao", "tempo_comparacao", "proporcoes_denominadores", "ambiguidades", "limites_escopo"]
    origem: Literal["documental_sintetica"] = "documental_sintetica"
    evidencia_ids: list[str] = Field(min_length=1)
    decisao: Literal["executar", "clarificar", "fora_escopo", "nao_respondível"]
    interpretacao: Interpretacao | None = None
    alternativas: list[Interpretacao] = Field(default_factory=list)
    lacunas: list[str] = Field(default_factory=list)
    esclarecimento: str | None = None
    motivo: str = Field(min_length=1)
    razao_limitacao: Literal["ausencia_local", "denominador_externo", "causalidade", "populacao_nao_observada", "fora_escopo_clinico"] | None = None
    spans: list[Span] = Field(default_factory=list)
    disponibilidade: Disponibilidade = Field(default_factory=Disponibilidade)
    revisao: Revisao = Field(default_factory=Revisao)
    pendencias: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validar_decisao(self) -> Exemplo:
        if self.decisao == "executar" and self.interpretacao is None:
            raise ValueError("executar exige interpretação")
        if self.decisao == "clarificar":
            if not self.esclarecimento or (not self.lacunas and len(self.alternativas) < 2):
                raise ValueError("clarificar exige pergunta e lacuna ou alternativas")
            if self.interpretacao is not None:
                raise ValueError("clarificar não permite interpretação única executável")
        if self.decisao in {"fora_escopo", "nao_respondível"}:
            if self.interpretacao is not None or self.razao_limitacao is None:
                raise ValueError("recusa exige razão tipada e não permite consulta executável")
        elif self.razao_limitacao is not None:
            raise ValueError("razão de limitação só se aplica a recusas")
        if (self.conversa_id is None) != (self.turno is None):
            raise ValueError("conversa e turno devem ser informados juntos")
        if self.turno is not None and self.turno < 1:
            raise ValueError("turno começa em 1")
        return self
