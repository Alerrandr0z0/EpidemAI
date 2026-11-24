"""Contrato Pydantic do desenho experimental NLU v7 e solver MILP 3D (HiGHS)."""

from __future__ import annotations

import hashlib
import json
import platform
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pydantic
import scipy
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from epidemai.nlu.contrato_nlu_unificado import ComponenteNLU, Trecho, decisoes_para_versao
from epidemai.nlu.grafos_nlu import classificar_topologia_componentes

DECISOES_K5 = decisoes_para_versao("2.0.0")
ARIDADES_REPRESENTAVEIS = (1, 2, 3, 4)
TOPOLOGIAS_PRINCIPAIS = ("unico", "independente", "linear", "convergente", "divergente", "misto")


class _EstritoModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EncoderDesenho(_EstritoModel):
    id: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    ajuste: str = Field(min_length=1)
    baseline_arquitetural: str = Field(min_length=1)
    bloco_tokens: int = Field(ge=64)
    orcamento_tokens: int = Field(ge=128)
    max_componentes: int = Field(ge=1, le=8)


class ParticaoSpecDesenho(_EstritoModel):
    perguntas: int = Field(ge=1)
    representaveis: int = Field(ge=1)
    globais: int = Field(ge=0)
    indice_por_decisao: int = Field(ge=1)
    por_componentes_representaveis: dict[str, int]
    min_convergentes: int = Field(ge=0)
    min_divergentes: int = Field(ge=0)
    max_proporcao_arestas_reversas: float = Field(default=0.15, ge=0.0, le=1.0)
    max_variantes_por_raiz: int | None = Field(default=None, ge=1)
    min_raizes: int | None = Field(default=None, ge=1)
    min_lineares_quatro_componentes: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _checar_somas(self) -> ParticaoSpecDesenho:
        if self.representaveis + self.globais != self.perguntas:
            raise ValueError("representaveis + globais deve igualar perguntas")
        if sum(self.por_componentes_representaveis.values()) != self.representaveis:
            raise ValueError("soma de por_componentes_representaveis deve igualar representaveis")
        if self.indice_por_decisao * len(DECISOES_K5) != self.representaveis:
            raise ValueError("indice_por_decisao * 5 deve igualar representaveis")
        return self


class SegregacaoDesenho(_EstritoModel):
    unidade: str
    eixos_novos_planejados: int = Field(ge=1)
    min_raizes_entre_particoes: str
    avaliacao_max_perguntas_por_raiz: int = Field(ge=1)
    reserva_custodiante: str
    reserva_v7_criada: bool
    reserva_historica_permitida_na_geracao: bool


class TreinamentoDesenho(_EstritoModel):
    sementes_pre_registradas: list[int]
    primeira_execucao: int
    epocas_max: int = Field(ge=1)
    batch_size_referencia: int = Field(ge=1)
    lr_encoder: float = Field(gt=0.0)
    lr_cabecas: float = Field(gt=0.0)
    weight_decay: float = Field(ge=0.0)
    warmup_fracao: float = Field(ge=0.0, le=1.0)
    scheduler: str
    clip_grad_norm: float = Field(gt=0.0)
    minutos_max_por_run: int = Field(ge=1)
    minutos_gpu_max_total: int = Field(ge=1)
    repeticoes_automaticas_por_falha: int = Field(ge=0)
    ambiente_alvo: str
    gasto_financeiro_automatico_autorizado: int = Field(ge=0)
    provedor_gpu_autorizado: str | None
    politica: str


class PoliticaSuperficieDesenho(_EstritoModel):
    piso_conectivos_neutros: float = Field(ge=0.0, le=1.0)
    prop_preambulo_alvo: float = Field(ge=0.0, le=1.0)
    prop_historico_alvo: float = Field(ge=0.0, le=1.0)
    cramers_v_max: float = Field(gt=0.0, le=1.0)
    taxa_ruido_chat_holdout: list[float]
    quotas_estilo: dict[str, float] = Field(
        default_factory=lambda: {
            "telegrafico_chat": 0.25,
            "coloquial_tecnico": 0.25,
            "formal_institucional": 0.25,
            "indireto_eliptico_historico": 0.25,
        },
    )
    teto_abertura_rolante: float = Field(default=0.02, gt=0.0, le=0.2)
    top5_trigramas_iniciais_max: float = Field(default=0.20, gt=0.0, le=1.0)
    distinct_2_min: float = Field(default=0.55, ge=0.0, le=1.0)
    distinct_3_min: float = Field(default=0.70, ge=0.0, le=1.0)
    razao_rejeicao_estilo_max: float = Field(default=3.0, gt=1.0)


class ControleNegativoDesenho(_EstritoModel):
    n_min_negativos_faceis: int = Field(ge=100)
    n_min_negativos_dificeis: int = Field(ge=100)
    teto_fp_wilson95_inferior: float = Field(gt=0.0, le=0.5)


class RegraPilotoDesenho(_EstritoModel):
    teto_rejeicao_alinhador: float = Field(gt=0.0, le=1.0)
    teto_desacordo_ab: float = Field(gt=0.0, le=1.0)
    aviso_desacordo_ab_min: float = Field(ge=0.0, le=1.0)
    nivel_confianca: float = Field(gt=0.5, lt=1.0)


class DescontaminacaoDesenho(_EstritoModel):
    max_passagens_descontaminacao: int = Field(ge=1, le=5)
    pool_reserva_treino: int = Field(ge=0)
    limiar_cosseno_padrao: float = Field(gt=0.5, lt=1.0)
    teto_esqueleto_mascarado_k: int = Field(ge=1)
    max_tentativas_por_blueprint: int = Field(ge=1)


class MilpConfigDesenho(_EstritoModel):
    time_limit_segundos: float = Field(gt=0.0)
    mip_rel_gap: float = Field(ge=0.0)
    semente_highs: int
    pesos_lexicograficos: dict[str, float]


class LinhagemModeloRef(_EstritoModel):
    id: str | None = None
    familia: str = Field(min_length=1)
    modelo: str | None = None
    versao: str = Field(min_length=1)
    observacao: str | None = None
    contingencia: str | None = None


class MatrizLinhagensDesenho(_EstritoModel):
    regime: str
    observacao_honestidade: str
    linhagens_llm: list[LinhagemModeloRef]
    papeis: dict[str, dict[str, str]]

    @model_validator(mode="after")
    def _checar_papeis_obrigatorios(self) -> MatrizLinhagensDesenho:
        exigidos = {
            "gerador_a",
            "gerador_b",
            "gerador_c",
            "juiz_mig_1",
            "juiz_mig_2",
            "juiz_intencao_doc",
            "verificador_b_pertinencia",
            "verificador_c_sustentacao",
            "backbone_nlu",
        }
        ausentes = sorted(exigidos - set(self.papeis))
        if ausentes:
            raise ValueError(f"papeis ausentes na matriz_familias_linhagem: {ausentes}")
        for nome, spec in self.papeis.items():
            if not spec.get("familia") or not spec.get("modelo") or not spec.get("versao"):
                raise ValueError(f"papel incompleto na matriz_familias_linhagem: {nome}")
        if self.papeis["verificador_b_pertinencia"]["familia"] == self.papeis["verificador_c_sustentacao"]["familia"]:
            raise ValueError("verificadores b e c devem possuir linhagens distintas")
        return self


class EmendaDesenho(_EstritoModel):
    versao_anterior: str
    sha256_anterior: str
    versao_nova: str
    data: str
    motivo: str


class DesenhoExperimentalV7(_EstritoModel):
    versao: str
    versao_desenho: str
    ano_referencia: int = Field(ge=2024)
    estado: str
    natureza_holdout: str
    revisao_humana_pct: float = Field(ge=0.0, le=1.0)
    corpus_construido: bool
    treinamento_iniciado: bool
    contrato_proposto: str
    decisoes: list[str]
    encoder: EncoderDesenho
    particoes_planejadas: dict[str, ParticaoSpecDesenho]
    segregacao: SegregacaoDesenho
    treinamento: TreinamentoDesenho
    selecao: dict[str, Any]
    politica_seletiva: dict[str, Any]
    metas: dict[str, Any]
    revisao: dict[str, Any]
    pisos_familias_reportaveis: dict[str, dict[str, int]]
    politica_superficie: PoliticaSuperficieDesenho
    controle_negativo_documental: ControleNegativoDesenho
    regra_piloto: RegraPilotoDesenho
    descontaminacao: DescontaminacaoDesenho
    milp: MilpConfigDesenho
    matriz_familias_linhagem: MatrizLinhagensDesenho
    historico_emendas: list[EmendaDesenho]

    @model_validator(mode="after")
    def _checar_decisoes_e_pisos(self) -> DesenhoExperimentalV7:
        if tuple(self.decisoes) != tuple(DECISOES_K5):
            raise ValueError(f"decisoes invalidas: {self.decisoes}")
        for papel in ("treino", "dev_interno", "dev_calibracao", "holdout_externo", "reserva_confirmatoria"):
            if papel not in self.particoes_planejadas:
                raise ValueError(f"particao ausente em particoes_planejadas: {papel}")
        return self


def carregar_e_validar_desenho(caminho: Path) -> DesenhoExperimentalV7:
    """Carrega e valida ``desenho_experimental.json`` sob schema estrito."""
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    return DesenhoExperimentalV7.model_validate(dados)


def _componentes_teste_aridade(aridade: int, topo: str) -> list[ComponenteNLU] | None:
    def _comp(idx: int, deps: list[int]) -> ComponenteNLU:
        return ComponenteNLU(
            id=f"c{idx}",
            trecho=Trecho(fonte="pergunta", inicio=idx * 2, fim=idx * 2 + 1, texto="a"),
            decisao="executar",
            depende_de=[f"c{d}" for d in deps],
        )

    if topo == "unico" and aridade == 1:
        return [_comp(0, [])]
    if topo == "independente" and aridade >= 2:
        return [_comp(i, []) for i in range(aridade)]
    if topo == "linear" and aridade >= 2:
        return [_comp(i, [] if i == 0 else [i - 1]) for i in range(aridade)]
    if topo == "convergente" and aridade >= 3:
        return [_comp(i, list(range(aridade - 1)) if i == aridade - 1 else []) for i in range(aridade)]
    if topo == "divergente" and aridade >= 3:
        return [_comp(i, [] if i == 0 else [0]) for i in range(aridade)]
    if topo == "misto" and aridade == 3:
        return [_comp(0, []), _comp(1, [0]), _comp(2, [])]
    if topo == "misto" and aridade == 4:
        return [_comp(0, []), _comp(1, [0]), _comp(2, [0]), _comp(3, [1, 2])]
    return None


def derivar_tabela_viabilidade_3d() -> dict[int, tuple[str, ...]]:
    """Deriva topologias válidas por aridade diretamente de ``classificar_topologia_componentes``."""
    tabela: dict[int, tuple[str, ...]] = {}
    for aridade in ARIDADES_REPRESENTAVEIS:
        validas: list[str] = []
        for topo in TOPOLOGIAS_PRINCIPAIS:
            comps = _componentes_teste_aridade(aridade, topo)
            if comps is not None and classificar_topologia_componentes(comps, esclarecimento=None) == topo:
                validas.append(topo)
        tabela[aridade] = tuple(validas)
    return tabela


@dataclass(frozen=True)
class _CelulaVar:
    decisao: str
    aridade: int
    topologia: str
    cap_v6: int


def _construir_variaveis_e_restricoes_papel(
    spec: ParticaoSpecDesenho,
    tabela_viab: dict[int, tuple[str, ...]],
    estoque_v6: dict[tuple[str, int, str], int],
    permite_legado: bool,
    pesos: dict[str, float],
):
    celulas = [
        _CelulaVar(
            decisao=d,
            aridade=a,
            topologia=t,
            cap_v6=(int(estoque_v6.get((d, a, t), 0)) if permite_legado else 0),
        )
        for d in DECISOES_K5
        for a in ARIDADES_REPRESENTAVEIS
        for t in tabela_viab[a]
    ]
    n_cel = len(celulas)
    # Variáveis: [0..n_cel) x_v6, [n_cel..2*n_cel) x_sin, [2*n_cel..3*n_cel) z_copres,
    # deltas_da (20 * 2) para balanceamento (decisao x aridade), deltas_t (2 * n_cel) para topologia.
    n_da = len(DECISOES_K5) * len(ARIDADES_REPRESENTAVEIS)
    off_sin = n_cel
    off_z = 2 * n_cel
    off_da_pos = 3 * n_cel
    off_da_neg = off_da_pos + n_da
    off_dt_pos = off_da_neg + n_da
    off_dt_neg = off_dt_pos + n_cel
    n_vars = off_dt_neg + n_cel

    integrality = np.ones(n_vars, dtype=int)
    lb = np.zeros(n_vars, dtype=float)
    ub = np.full(n_vars, float(spec.representaveis), dtype=float)
    for idx, cel in enumerate(celulas):
        ub[idx] = float(cel.cap_v6)
        ub[off_z + idx] = 1.0 if cel.cap_v6 > 0 else 0.0
    integrality[off_da_pos:] = 0  # folgas contínuas (somam variáveis inteiras -> ótimos inteiros/fracionários livres)

    c_obj = np.zeros(n_vars, dtype=float)
    w_da = float(pesos.get("desvio_aridade_decisao", 1000.0))
    w_dt = float(pesos.get("desvio_uniforme_topologia", 100.0))
    w_cop = float(pesos.get("copresenca_v6_sintese", 1.0))
    c_obj[off_da_pos:off_dt_pos] = w_da
    c_obj[off_dt_pos:] = w_dt
    c_obj[off_z:off_da_pos] = -w_cop
    c_obj[:n_cel] = -0.01

    linhas: list[np.ndarray] = []
    lbs: list[float] = []
    ubs: list[float] = []

    def _add_row(coefs: dict[int, float], low: float, high: float) -> None:
        row = np.zeros(n_vars, dtype=float)
        for k, v in coefs.items():
            row[k] = v
        linhas.append(row)
        lbs.append(low)
        ubs.append(high)

    # 1. Cotas exatas por decisão
    for d in DECISOES_K5:
        _add_row(
            {i: 1.0 for i, cel in enumerate(celulas) if cel.decisao == d}
            | {off_sin + i: 1.0 for i, cel in enumerate(celulas) if cel.decisao == d},
            float(spec.indice_por_decisao),
            float(spec.indice_por_decisao),
        )

    # 2. Cotas exatas por aridade
    for a in ARIDADES_REPRESENTAVEIS:
        alvo_a = float(spec.por_componentes_representaveis[str(a)])
        _add_row(
            {i: 1.0 for i, cel in enumerate(celulas) if cel.aridade == a}
            | {off_sin + i: 1.0 for i, cel in enumerate(celulas) if cel.aridade == a},
            alvo_a,
            alvo_a,
        )

    # 3. Mínimos topológicos globais
    _add_row(
        {i: 1.0 for i, c in enumerate(celulas) if c.topologia == "convergente"}
        | {off_sin + i: 1.0 for i, c in enumerate(celulas) if c.topologia == "convergente"},
        float(spec.min_convergentes),
        float(spec.representaveis),
    )
    _add_row(
        {i: 1.0 for i, c in enumerate(celulas) if c.topologia == "divergente"}
        | {off_sin + i: 1.0 for i, c in enumerate(celulas) if c.topologia == "divergente"},
        float(spec.min_divergentes),
        float(spec.representaveis),
    )
    if spec.min_lineares_quatro_componentes > 0:
        _add_row(
            {i: 1.0 for i, c in enumerate(celulas) if c.aridade == 4 and c.topologia == "linear"}
            | {off_sin + i: 1.0 for i, c in enumerate(celulas) if c.aridade == 4 and c.topologia == "linear"},
            float(spec.min_lineares_quatro_componentes),
            float(spec.representaveis),
        )

    # 4. Piso mínimo de mistura de topologias em 3c/4c para cada decisão
    for a in (2, 3, 4):
        topos_a = tabela_viab[a]
        for d in DECISOES_K5:
            alvo_da = float(spec.indice_por_decisao * spec.por_componentes_representaveis[str(a)]) / float(spec.representaveis)
            piso_topo = max(1.0, float(int(alvo_da // (len(topos_a) * 2))))
            for t in topos_a:
                idx_cel = next(i for i, c in enumerate(celulas) if (c.decisao, c.aridade, c.topologia) == (d, a, t))
                _add_row({idx_cel: 1.0, off_sin + idx_cel: 1.0}, piso_topo, float(spec.representaveis))

    # 5. Alvo de balanceamento (decisao x aridade)
    da_idx = 0
    for d in DECISOES_K5:
        for a in ARIDADES_REPRESENTAVEIS:
            alvo_da = float(spec.indice_por_decisao * spec.por_componentes_representaveis[str(a)]) / float(spec.representaveis)
            idxs = [i for i, c in enumerate(celulas) if c.decisao == d and c.aridade == a]
            coefs = {i: 1.0 for i in idxs} | {off_sin + i: 1.0 for i in idxs}
            coefs[off_da_pos + da_idx] = -1.0
            coefs[off_da_neg + da_idx] = 1.0
            _add_row(coefs, alvo_da, alvo_da)
            da_idx += 1

    # 6. Alvo uniforme por topologia dentro de (decisao, aridade) + co-presença v6/síntese
    for i, cel in enumerate(celulas):
        alvo_da = float(spec.indice_por_decisao * spec.por_componentes_representaveis[str(cel.aridade)]) / float(spec.representaveis)
        alvo_t = alvo_da / float(len(tabela_viab[cel.aridade]))
        _add_row({i: 1.0, off_sin + i: 1.0, off_dt_pos + i: -1.0, off_dt_neg + i: 1.0}, alvo_t, alvo_t)
        if cel.cap_v6 > 0:
            _add_row({i: 1.0, off_z + i: -1.0}, 0.0, float(spec.representaveis))
            _add_row({off_sin + i: 1.0, off_z + i: -1.0}, 0.0, float(spec.representaveis))

    return celulas, n_cel, c_obj, integrality, Bounds(lb, ub), LinearConstraint(sparse.csr_matrix(np.vstack(linhas)), lbs, ubs)


def resolver_plano_testemunha_papel(
    papel: str,
    spec: ParticaoSpecDesenho,
    desenho: DesenhoExperimentalV7,
    estoque_v6_por_celula: dict[tuple[str, int, str], int] | None = None,
) -> dict[str, Any]:
    """Resolve plano inteiro exato via ``scipy.optimize.milp`` (HiGHS) para uma partição."""
    tabela_viab = derivar_tabela_viabilidade_3d()
    estoque = estoque_v6_por_celula or {}
    permite_legado = papel == "treino"
    celulas, n_cel, c_obj, integrality, bounds, constraint = _construir_variaveis_e_restricoes_papel(
        spec, tabela_viab, estoque, permite_legado, desenho.milp.pesos_lexicograficos,
    )
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=bounds,
        constraints=constraint,
        options={
            "time_limit": desenho.milp.time_limit_segundos,
            "mip_rel_gap": desenho.milp.mip_rel_gap,
        },
    )
    if not res.success or res.x is None:
        raise ValueError(f"MILP inviavel para particao {papel}: {res.message}")

    alocacoes: list[dict[str, Any]] = []
    for i, cel in enumerate(celulas):
        q_v6 = int(round(float(res.x[i])))
        q_sin = int(round(float(res.x[n_cel + i])))
        if abs(q_v6 - res.x[i]) > 1e-6 or abs(q_sin - res.x[n_cel + i]) > 1e-6:
            raise ValueError(f"solucao nao inteira do solver em {papel}/{cel}")
        alocacoes.append({
            "decisao": cel.decisao,
            "aridade": cel.aridade,
            "topologia": cel.topologia,
            "v6_legado": q_v6,
            "v7_sintese": q_sin,
            "total": q_v6 + q_sin,
        })

    plano = {
        "papel": papel,
        "status_solver": int(res.status),
        "objetivo": round(float(res.fun), 6),
        "alocacoes": alocacoes,
    }
    verificar_plano_testemunha_papel(plano, spec, estoque, permite_legado=permite_legado)
    return plano


def verificar_plano_testemunha_papel(
    plano: dict[str, Any],
    spec: ParticaoSpecDesenho,
    estoque_v6_por_celula: dict[tuple[str, int, str], int] | None = None,
    *,
    permite_legado: bool = True,
) -> None:
    """Verifica em Python puro integralidade e todas as restrições do plano testemunha."""
    tabela_viab = derivar_tabela_viabilidade_3d()
    estoque = estoque_v6_por_celula or {}
    por_dec: dict[str, int] = defaultdict(int)
    por_ar: dict[int, int] = defaultdict(int)
    por_topo: dict[str, int] = defaultdict(int)
    lin_4c = 0
    total = 0

    for item in plano["alocacoes"]:
        d, a, t = item["decisao"], int(item["aridade"]), item["topologia"]
        if t not in tabela_viab.get(a, ()):
            raise ValueError(f"celula impossivel na matriz 3D: {(d, a, t)}")
        q_v6, q_sin = int(item["v6_legado"]), int(item["v7_sintese"])
        if q_v6 < 0 or q_sin < 0 or item["total"] != q_v6 + q_sin:
            raise ValueError(f"contagem invalida na celula {(d, a, t)}: {item}")
        if not permite_legado and q_v6 > 0:
            raise ValueError(f"legado v6 proibido nesta particao: {plano['papel']}")
        if q_v6 > int(estoque.get((d, a, t), 0)):
            raise ValueError(f"alocacao v6 excede estoque em {(d, a, t)}")
        tot = q_v6 + q_sin
        por_dec[d] += tot
        por_ar[a] += tot
        por_topo[t] += tot
        if a == 4 and t == "linear":
            lin_4c += tot
        total += tot

    if total != spec.representaveis:
        raise ValueError(f"total MILP={total}, esperado {spec.representaveis}")
    for d in DECISOES_K5:
        if por_dec[d] != spec.indice_por_decisao:
            raise ValueError(f"decisao {d}={por_dec[d]}, esperado {spec.indice_por_decisao}")
    for a in ARIDADES_REPRESENTAVEIS:
        esp_a = int(spec.por_componentes_representaveis[str(a)])
        if por_ar[a] != esp_a:
            raise ValueError(f"aridade {a}={por_ar[a]}, esperado {esp_a}")
    if por_topo["convergente"] < spec.min_convergentes:
        raise ValueError(f"convergente={por_topo['convergente']} < {spec.min_convergentes}")
    if por_topo["divergente"] < spec.min_divergentes:
        raise ValueError(f"divergente={por_topo['divergente']} < {spec.min_divergentes}")
    if lin_4c < spec.min_lineares_quatro_componentes:
        raise ValueError(f"linear 4c={lin_4c} < {spec.min_lineares_quatro_componentes}")


def gerar_e_persistir_plano_testemunha(
    destino: Path,
    desenho: DesenhoExperimentalV7,
    *,
    estoque_v6_por_celula: dict[tuple[str, int, str], int] | None = None,
    papeis: tuple[str, ...] = ("treino", "dev_interno", "dev_calibracao", "holdout_externo"),
) -> dict[str, Any]:
    """Gera planos testemunha MILP para as partições, salva em arquivo e registra SHA-256."""
    planos = {
        papel: resolver_plano_testemunha_papel(
            papel, desenho.particoes_planejadas[papel], desenho,
            estoque_v6_por_celula=(estoque_v6_por_celula if papel == "treino" else {}),
        )
        for papel in papeis
    }
    envelope = {
        "versao_desenho": desenho.versao_desenho,
        "ambiente": {
            "python": platform.python_version(),
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "pydantic": pydantic.__version__,
        },
        "planos": planos,
    }
    raw = (json.dumps(envelope, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes(raw)
    return {"arquivo": str(destino), "sha256": hashlib.sha256(raw).hexdigest(), "envelope": envelope}


def calcular_cramers_v(contingencia: np.ndarray) -> float:
    """Calcula Cramér's V robusto com guarda para linhas/colunas constantes."""
    mat = np.asarray(contingencia, dtype=float)
    n = float(mat.sum())
    if n <= 0.0 or min(mat.shape) < 2:
        return 0.0
    row_sum = mat.sum(axis=1, keepdims=True)
    col_sum = mat.sum(axis=0, keepdims=True)
    esperado = (row_sum @ col_sum) / n
    mask = esperado > 0
    chi2 = float(np.sum(((mat[mask] - esperado[mask]) ** 2) / esperado[mask]))
    denom = n * float(min(mat.shape) - 1)
    return float(np.sqrt(chi2 / denom)) if denom > 0.0 else 0.0
