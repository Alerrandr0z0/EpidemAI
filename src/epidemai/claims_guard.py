"""
FACT PACK COM CLAIMS TIPADAS E CLAIMS GUARD (TASK 3)
====================================================
Contrato tipado de fatos extraídos de consultas analíticas para fundamentação
estrita de sínteses conversacionais e prevenção de alucinações numéricas.

Invariantes:
1. Sem isenção para números de 1 ou 2 dígitos: contagens pequenas (1, 2, 3...)
   precisam ter lastro explícito em uma claim ou período.
2. Canonicalização de separadores numéricos: 2.445 (pt-BR), 2,445 (EN) e 2445
   possuem equivalência semântica para validação exata.
3. Vizinhança demográfica: consultas escalares territoriais enriquecem o pacote
   com vizinhos mais próximos na coorte e total local e municipal.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import settings
from .db_utils import conectar_readonly, _conectar_readonly
from .guard import GuardVerdict

log = logging.getLogger(__name__)

# Padrão para números com separadores de milhar e decimais ou inteiros soltos
REGEX_NUMERO = re.compile(
    r"\b[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?\b"  # 2.445 ou 2.445,50
    r"|\b[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?\b"  # 2,445 ou 2,445.50
    r"|\b\d+,\d+\b"                             # 12,5 ou 0,001
    r"|\b\d+\.\d+\b"                             # 12.5 ou 0.001
    r"|\b\d+\b"                                  # 75, 12, 0
)

# Termos clínicos e epidemiológicos cujo sufixo numérico não é quantidade solta
REGEX_TERMOS_IGNORADOS = re.compile(
    r"\b(?:covid-19|sars-cov-2|sars-cov-1|influenza\s+a/h1n1)\b",
    re.IGNORECASE,
)


def canonicalizar_numero(s: str) -> int | float | None:
    """Normaliza representações numéricas (pt-BR e EN) para int ou float."""
    s = s.strip()
    if not s:
        return None

    # 1. Inteiro simples: ex. "2445", "75", "0"
    if re.fullmatch(r"\d+", s):
        return int(s)

    # 2. pt-BR com separador de milhar: ex. "2.445", "10.000.000"
    if re.fullmatch(r"[1-9]\d{0,2}(?:\.\d{3})+", s):
        return int(s.replace(".", ""))

    # 3. EN com separador de milhar: ex. "2,445", "10,000,000"
    if re.fullmatch(r"[1-9]\d{0,2}(?:,\d{3})+", s):
        return int(s.replace(",", ""))

    # 4. pt-BR com milhar e decimais: ex. "2.445,5"
    if re.fullmatch(r"[1-9]\d{0,2}(?:\.\d{3})+,\d+", s):
        val = float(s.replace(".", "").replace(",", "."))
        return int(val) if val.is_integer() else val

    # 5. EN com milhar e decimais: ex. "2,445.5"
    if re.fullmatch(r"[1-9]\d{0,2}(?:,\d{3})+\.\d+", s):
        val = float(s.replace(",", ""))
        return int(val) if val.is_integer() else val

    # 6. Decimais com vírgula: ex. "12,5"
    if re.fullmatch(r"\d+,\d+", s):
        val = float(s.replace(",", "."))
        return int(val) if val.is_integer() else val

    # 7. Decimais com ponto: ex. "12.5"
    if re.fullmatch(r"\d+\.\d+", s):
        val = float(s)
        return int(val) if val.is_integer() else val

    return None


def extrair_anos_periodo(texto: str) -> set[int]:
    """Extrai anos individuais e intervalos (ex: '2021 a 2025' -> {2021..2025})."""
    anos: set[int] = set()
    m_range = re.findall(r"\b(20\d\d)\s*(?:a|até|-)\s*(20\d\d)\b", texto)
    for a1, a2 in m_range:
        inicio, fim = int(a1), int(a2)
        if inicio <= fim:
            anos.update(range(inicio, fim + 1))
        else:
            anos.update([inicio, fim])
    m_single = re.findall(r"\b(20\d\d)\b", texto)
    for a in m_single:
        anos.add(int(a))
    return anos


def extrair_numeros_brutos(texto: str) -> list[str]:
    """Extrai ocorrências de numerais no texto após mascarar termos fixos como COVID-19."""
    texto_limpo = REGEX_TERMOS_IGNORADOS.sub(" ", texto)
    return REGEX_NUMERO.findall(texto_limpo)


@dataclass
class ClaimTipada:
    """Afirmação factual elementar derivada diretamente do SQLite."""
    entidade: str
    metrica: str
    valor: int | float
    periodo: str


@dataclass
class FactPack:
    """Conjunto autocontido de fatos autorizados para síntese conversacional."""
    claims: list[ClaimTipada] = field(default_factory=list)
    periodo_extenso: str = ""
    coorte: str = ""
    valores_validos: dict[int | float, list[Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.valores_validos:
            self._compilar_valores_validos()

    def _compilar_valores_validos(self) -> None:
        self.valores_validos = {}

        # 1. Claims: valores numéricos e números embutidos nas entidades
        for c in self.claims:
            self.valores_validos.setdefault(c.valor, []).append(c)
            if isinstance(c.valor, float) and c.valor.is_integer():
                self.valores_validos.setdefault(int(c.valor), []).append(c)

            for num_str in extrair_numeros_brutos(c.entidade):
                v = canonicalizar_numero(num_str)
                if v is not None:
                    self.valores_validos.setdefault(v, []).append(f"entidade: {c.entidade}")

            for ano in extrair_anos_periodo(c.periodo):
                self.valores_validos.setdefault(ano, []).append(f"periodo: {c.periodo}")

        # 2. Período extenso
        if self.periodo_extenso:
            for ano in extrair_anos_periodo(self.periodo_extenso):
                self.valores_validos.setdefault(ano, []).append(f"periodo_extenso: {self.periodo_extenso}")
            for num_str in extrair_numeros_brutos(self.periodo_extenso):
                v = canonicalizar_numero(num_str)
                if v is not None:
                    self.valores_validos.setdefault(v, []).append(f"periodo_extenso: {self.periodo_extenso}")

    def valores_da_claim(self, c: ClaimTipada) -> list[int | float]:
        """Valores canônicos pelos quais a claim é indexada em valores_validos."""
        valores = [c.valor]
        if isinstance(c.valor, float) and c.valor.is_integer():
            valores.append(int(c.valor))
        return valores


# Palavras genéricas que não identificam uma entidade para fins de atribuição
_STOPWORDS_ENTIDADE = {
    "caso", "casos", "anos", "ano", "total", "numerador", "denominador",
    "notificados", "registrados", "em", "no", "na", "de", "do", "da",
    "dos", "das", "para", "com", "faixa", "idade", "pessoas", "faixa_etaria",
}


def _tokens_entidade_e_periodo(
    fact_pack: FactPack,
) -> tuple[dict[str, set[int]], dict[str, set[int]]]:
    """Mapeia tokens distintivos separando entidade e período.

    Retorna:
        tuple[dict[str, set[int]], dict[str, set[int]]]:
            - tokens_entidade: mapeia termos distintivos da entidade para os índices das claims
            - tokens_periodo: mapeia anos do período para os índices das claims

    Essa separação impede que a menção a um período compartilhado (ex: 2021 a 2025)
    anule a verificação da entidade e permita permutar valores entre grupos.
    """
    tokens_entidade: dict[str, set[int]] = {}
    tokens_periodo: dict[str, set[int]] = {}

    for idx, c in enumerate(fact_pack.claims):
        termos_e = set(re.findall(r"[a-záéíóúâêôãõàç]{4,}|\d+", c.entidade.lower()))
        termos_e -= _STOPWORDS_ENTIDADE
        for t in termos_e:
            tokens_entidade.setdefault(t, set()).add(idx)

        anos_p = {str(a) for a in extrair_anos_periodo(c.periodo)}
        for a in anos_p:
            tokens_periodo.setdefault(a, set()).add(idx)

    return tokens_entidade, tokens_periodo


def _regex_token(token: str) -> re.Pattern:
    """Regex com fronteira de token, tolerando acentos nas bordas."""
    return re.compile(
        rf"(?<![0-9a-záéíóúâêôãõàç])({re.escape(token)})(?![0-9a-záéíóúâêôãõàç])"
    )


def quebrar_clausulas(texto: str) -> list[str]:
    """Divide o texto em orações/frases respeitando pontuações e conjunções.

    Preserva números formatados com ponto ou vírgula (ex: 2.445 ou 12,5) sem
    confundi-los com delimitadores de sentença.
    """
    padrao = r"(?:(?<!\d)\.(?!\d)|\;|\n|\s+e\s+|\s*,\s*e\s+|\s*,\s*mas\s+|\s*,\s*enquanto\s+)"
    partes = re.split(padrao, texto, flags=re.IGNORECASE)
    return [p.strip() for p in partes if p.strip()]


class ClaimsGuard:
    """Verifica correspondência exata de números no texto contra o FactPack.

    Além de checar o pertencimento do número ao conjunto de valores autorizados,
    o guard valida a **atribuição entidade↔número** e **ano↔número**: para cada
    numeral do texto, as entidades e anos citados na mesma oração/frase precisam
    corresponder à claim dona daquele valor — reprovando permutações de
    valores entre entidades e anos (Review Focus #4 do plano).
    """

    def __init__(self, fact_pack: FactPack):
        self.fact_pack = fact_pack

    def verificar(self, texto: str) -> GuardVerdict:
        if not texto or not texto.strip():
            return GuardVerdict(aprovado=False, aviso="resposta vazia")

        tokens_entidade, tokens_periodo = _tokens_entidade_e_periodo(self.fact_pack)
        clausulas = quebrar_clausulas(texto)

        sem_lastro: list[str] = []
        permutados: list[str] = []

        for cl in clausulas:
            cl_masked = REGEX_TERMOS_IGNORADOS.sub(" ", cl)
            numeros = extrair_numeros_brutos(cl_masked)
            if not numeros:
                continue

            entidades_mencionadas: set[int] = set()
            periodos_mencionados: set[int] = set()
            cl_lower = cl.lower()

            matched_tokens: list[tuple[str, set[int]]] = []
            for token, idxs in tokens_entidade.items():
                if _regex_token(token).search(cl_lower):
                    matched_tokens.append((token, idxs))

            if matched_tokens:
                min_size = min(len(idxs) for _, idxs in matched_tokens)
                for _, idxs in matched_tokens:
                    if len(idxs) == min_size:
                        entidades_mencionadas |= idxs

            for token, idxs in tokens_periodo.items():
                if _regex_token(token).search(cl_lower):
                    periodos_mencionados |= idxs

            for num_str in numeros:
                canon = canonicalizar_numero(num_str)
                if canon is None or canon not in self.fact_pack.valores_validos:
                    sem_lastro.append(num_str)
                    continue

                cand_claims = {
                    i
                    for i, c in enumerate(self.fact_pack.claims)
                    if canon in self.fact_pack.valores_da_claim(c)
                }
                if not cand_claims:
                    # Número autorizado via período ou numeral textual (ex: ano do período)
                    continue

                # 1. Se a oração menciona entidades específicas, o valor DEVE pertencer a uma delas
                if entidades_mencionadas and not (cand_claims & entidades_mencionadas):
                    permutados.append(num_str)
                    continue

                # 2. Se a oração menciona anos específicos, o valor DEVE pertencer a um deles
                if periodos_mencionados and not (cand_claims & periodos_mencionados):
                    permutados.append(num_str)
                    continue

        sem_lastro_unicos = list(dict.fromkeys(sem_lastro + permutados))
        if sem_lastro_unicos:
            aviso = (
                "A resposta atribui números reais do FactPack à entidade/ano errado (possível permutação de valores)."
                if permutados and not sem_lastro
                else "A resposta contém números sem correspondência nas claims do FactPack."
            )
            return GuardVerdict(
                aprovado=False,
                numeros_sem_lastro=sem_lastro_unicos,
                aviso=aviso,
            )

        return GuardVerdict(aprovado=True)


def _formatar_nome_bairro(bairro_raw: str) -> str:
    b_upper = bairro_raw.strip().upper()
    sub_map = {
        "ALTO DO SUMARE": "Alto do Sumaré",
        "ALTO DA CONCEICAO": "Alto da Conceição",
        "ALTO DA BELA VISTA": "Alto da Bela Vista",
        "ALTO DE SAO MANOEL": "Alto de São Manoel",
        "ABOLICOES": "Abolições",
        "BOA VISTA": "Boa Vista",
        "BOM JARDIM": "Bom Jardim",
        "BOM JESUS": "Bom Jesus",
        "CENTRO": "Centro",
        "COSTA E SILVA": "Costa e Silva",
        "DOM JAIME CAMARA": "Dom Jaime Câmara",
        "DOZE ANOS": "Doze Anos",
        "GOV DIX SEPT ROSADO": "Gov. Dix-Sept Rosado",
        "ILHA DE SANTA LUZIA": "Ilha de Santa Luzia",
        "LAGOA DO MATO": "Lagoa do Mato",
        "MONSENHOR ALFREDO SIMONETI": "Monsenhor Alfredo Simonetti",
        "NOVA BETANIA": "Nova Betânia",
        "PAREDOES": "Paredões",
        "PLANALTO 13 DE MAIO": "Planalto 13 de Maio",
        "REDENCAO": "Redenção",
        "RINCAO": "Rincão",
        "SANTO ANTONIO": "Santo Antônio",
        "SANTA DELMIRA": "Santa Delmira",
        "SANTA JULIA": "Santa Júlia",
    }
    if b_upper in sub_map:
        return sub_map[b_upper]
    partes = b_upper.lower().split()
    preps = {"do", "da", "de", "dos", "das", "e"}
    return " ".join(p if p in preps else p.capitalize() for p in partes)


def _preposicao_bairro(nome_bairro: str) -> str:
    n = nome_bairro.lower()
    if n.startswith("ilha") or n.startswith("lagoa") or n.startswith("boa") or n.startswith("nova") or n.startswith("santa"):
        return f"na {nome_bairro}"
    if n.startswith("abolições") or n.startswith("abolicoes"):
        return f"nas {nome_bairro}"
    return f"no {nome_bairro}"


def _formatar_periodo_extenso(filtros: dict[str, Any]) -> str:
    anos = filtros.get("anos_epi") or []
    if anos:
        anos_sorted = sorted(anos)
        if len(anos_sorted) == 1:
            return str(anos_sorted[0])
        elif anos_sorted == list(range(anos_sorted[0], anos_sorted[-1] + 1)):
            return f"{anos_sorted[0]} a {anos_sorted[-1]}"
        else:
            return ", ".join(str(a) for a in anos_sorted)
    periodo = filtros.get("periodo")
    if periodo and isinstance(periodo, dict):
        de = periodo.get("de")
        ate = periodo.get("ate")
        if de and ate:
            return f"{str(de)[:4]} a {str(ate)[:4]}"
    return "2021 a 2025"


def _extrair_slots_consulta(consulta: dict[str, Any]) -> dict[str, Any]:
    """Extrai slots demográficos, territoriais e temporais de um dict de consulta ou QuerySpec."""
    filtros_raw = consulta.get("filtros") or {}
    idade_raw = consulta.get("idade")
    tempo_raw = consulta.get("tempo")

    bairros: list[str] = []
    sexo: str | None = None
    anos_epi: list[int] = []
    classi_fin: list[int] = []
    idade_anos: int | None = None
    idade_min: int | None = None
    idade_max: int | None = None
    faixa_etaria: str | None = None
    periodo: dict[str, Any] | None = None

    if isinstance(filtros_raw, list):
        for cond in filtros_raw:
            if not isinstance(cond, dict):
                cond = getattr(cond, "__dict__", {})
            campo = str(cond.get("campo", "")).strip().lower()
            val = cond.get("valor")
            if campo in ("bairro", "bairro_ref"):
                if isinstance(val, list):
                    bairros.extend(str(v) for v in val)
                elif val:
                    bairros.append(str(val))
            elif campo in ("sexo", "cs_sexo"):
                sexo = str(val) if val else None
            elif campo in ("ano_epi", "ano"):
                if isinstance(val, list):
                    anos_epi.extend(int(v) for v in val)
                elif val is not None:
                    anos_epi.append(int(val))
            elif campo == "classi_fin":
                if isinstance(val, list):
                    classi_fin.extend(int(v) for v in val)
                elif val is not None:
                    classi_fin.append(int(val))
    elif isinstance(filtros_raw, dict):
        bairros = list(filtros_raw.get("bairros") or [])
        sexo = filtros_raw.get("sexo")
        anos_epi = list(filtros_raw.get("anos_epi") or [])
        classi_fin = list(filtros_raw.get("classi_fin") or [])
        idade_anos = filtros_raw.get("idade_anos")
        idade_min = filtros_raw.get("idade_min")
        idade_max = filtros_raw.get("idade_max")
        faixa_etaria = filtros_raw.get("faixa_etaria")
        periodo = filtros_raw.get("periodo")

    # Idade expressa
    if idade_raw and isinstance(idade_raw, dict):
        op = idade_raw.get("operador")
        val = idade_raw.get("valor")
        val_ate = idade_raw.get("valor_ate")
        if op == "exato":
            idade_anos = val
        elif op == "entre":
            idade_min, idade_max = val, val_ate
        elif op == "menor" and val == 2:
            faixa_etaria = "menor_2"
        elif op == "maior_igual" and val == 60:
            faixa_etaria = "idoso_60_mais"
        elif op == "maior_igual":
            idade_min = val
        elif op == "menor_igual":
            idade_max = val

    # Tempo
    if tempo_raw and isinstance(tempo_raw, dict):
        periodo = {"de": tempo_raw.get("de"), "ate": tempo_raw.get("ate")}

    # Dimensões canônicas como lista de str
    dimensoes_raw = consulta.get("dimensoes") or []
    dimensoes: list[str] = []
    for d in dimensoes_raw:
        if isinstance(d, dict):
            campo = d.get("campo")
            if campo:
                dimensoes.append(str(campo))
        elif hasattr(d, "campo"):
            dimensoes.append(str(d.campo))
        elif hasattr(d, "value"):
            dimensoes.append(str(d.value))
        elif isinstance(d, str):
            dimensoes.append(d)

    return {
        "bairros": bairros,
        "sexo": sexo,
        "anos_epi": anos_epi,
        "classi_fin": classi_fin,
        "idade_anos": idade_anos,
        "idade_min": idade_min,
        "idade_max": idade_max,
        "faixa_etaria": faixa_etaria,
        "periodo": periodo,
        "dimensoes": dimensoes,
    }


def construir_fact_pack(
    resultado: dict[str, Any],
    db_path: Path | str | None = None,
) -> FactPack:
    """Compila o FactPack a partir do ResultadoConsulta e executa enriquecimento de coorte."""
    consulta = resultado.get("consulta") or {}
    slots = _extrair_slots_consulta(consulta)
    metrica_dict = resultado.get("metrica") or {}
    metrica_id = metrica_dict.get("id", "casos_notificados")
    periodo_extenso = _formatar_periodo_extenso(slots)
    claims: list[ClaimTipada] = []

    # Extração de demografia
    sexo = slots["sexo"]
    sexo_str = "homens" if sexo == "M" else ("mulheres" if sexo == "F" else "pessoas")
    idade = slots["idade_anos"]

    if idade is not None:
        demog = f"{sexo_str} de {idade} anos"
    elif slots["idade_min"] is not None and slots["idade_max"] is not None:
        demog = f"{sexo_str} de {slots['idade_min']} a {slots['idade_max']} anos"
    elif slots["faixa_etaria"] == "menor_2":
        demog = f"{sexo_str} menores de 2 anos"
    elif slots["faixa_etaria"] == "idoso_60_mais":
        demog = f"{sexo_str} idosos (60+ anos)"
    else:
        demog = sexo_str if sexo_str != "pessoas" else "casos"

    bairros = slots["bairros"]
    if bairros:
        nome_b = _formatar_nome_bairro(bairros[0])
        prep_b = _preposicao_bairro(nome_b)
        entidade_principal = f"{demog} {prep_b}"
    else:
        entidade_principal = f"{demog} em Mossoró"

    # 1. Tratar séries temporais ou ranking
    serie = resultado.get("serie")
    if serie is not None:
        # I1: o rótulo do item da série vem da dimensão em análise (ex: "ano_epi"),
        # e a claim temporal recebe o período próprio do item (ex: "2021") —
        # nunca entidade vazia nem rótulos idênticos entre itens.
        dimensoes = slots["dimensoes"]
        for item in serie:
            rotulo_val = None
            for d in dimensoes:
                if d in item and item[d] is not None:
                    rotulo_val = item[d]
                    if d == "classi_fin":
                        try:
                            from .vocabulario import NOMES_CLASSI_FIN

                            rotulo_val = NOMES_CLASSI_FIN.get(int(rotulo_val), rotulo_val)
                        except (ValueError, TypeError):
                            pass
                    break
            if rotulo_val is None:
                rotulo_val = item.get("rotulo") or item.get("dimensao") or item.get("chave")
            rotulo = str(rotulo_val) if rotulo_val is not None else ""

            periodo_claim = periodo_extenso
            if item.get("ano_epi") is not None:
                periodo_claim = str(int(item["ano_epi"]))

            entidade_claim = f"{rotulo} ({entidade_principal})" if rotulo else entidade_principal
            v = item.get("valor", 0)
            claims.append(
                ClaimTipada(
                    entidade=entidade_claim,
                    metrica=metrica_id,
                    valor=v if v is not None else 0,
                    periodo=periodo_claim,
                )
            )

    # 2. Tratar resultado escalar
    else:
        valor_principal = resultado.get("valor")
        if valor_principal is None:
            valor_principal = 0
        claims.append(
            ClaimTipada(
                entidade=entidade_principal,
                metrica=metrica_id,
                valor=valor_principal,
                periodo=periodo_extenso,
            )
        )

        if resultado.get("numerador") and resultado["numerador"].get("valor") is not None:
            claims.append(
                ClaimTipada(
                    entidade=f"numerador ({entidade_principal})",
                    metrica="numerador",
                    valor=resultado["numerador"]["valor"],
                    periodo=periodo_extenso,
                )
            )
        if resultado.get("denominador") and resultado["denominador"].get("valor") is not None:
            claims.append(
                ClaimTipada(
                    entidade=f"denominador ({entidade_principal})",
                    metrica="denominador",
                    valor=resultado["denominador"]["valor"],
                    periodo=periodo_extenso,
                )
            )

    # 3. Enriquecimento de coorte para consulta territorial escalar
    if bairros and sexo:
        bairro_raw = bairros[0]
        nome_b = _formatar_nome_bairro(bairro_raw)
        prep_b = _preposicao_bairro(nome_b)
        db = db_path or settings.srag_db

        if db and Path(db).exists():
            try:
                with _conectar_readonly(db) as conn:
                    # Filtro temporal para a coorte e vizinhos (evita estampar números de 5 anos em ano único)
                    anos = slots["anos_epi"]
                    periodo_filtro = slots["periodo"]
                    cond_temporal = ""
                    params_temporal: list[Any] = []
                    if anos:
                        placeholders = ", ".join(["?"] * len(anos))
                        cond_temporal = f" AND CAST(strftime('%Y', DT_SIN_PRI) AS INTEGER) IN ({placeholders})"
                        params_temporal = list(anos)
                    elif periodo_filtro and isinstance(periodo_filtro, dict):
                        de = periodo_filtro.get("de")
                        ate = periodo_filtro.get("ate")
                        if de and ate:
                            cond_temporal = " AND DT_SIN_PRI BETWEEN ? AND ?"
                            params_temporal = [str(de)[:10], str(ate)[:10]]

                    # Total da coorte demográfica no bairro
                    cur = conn.execute(
                        f"SELECT COUNT(*) FROM casos_srag WHERE BAIRRO_REF = ? AND CS_SEXO = ?{cond_temporal}",
                        [bairro_raw, sexo] + params_temporal,
                    )
                    tot_coorte = cur.fetchone()[0]
                    claims.append(
                        ClaimTipada(
                            entidade=f"{sexo_str} {prep_b}",
                            metrica="total_casos",
                            valor=tot_coorte,
                            periodo=periodo_extenso,
                        )
                    )

                    # Vizinhos mais próximos na coorte (se idade_anos estiver ativa)
                    if idade is not None:
                        cur = conn.execute(
                            f"""
                            SELECT (CASE WHEN TP_IDADE = 3 OR TP_IDADE IS NULL THEN NU_IDADE_N
                                         WHEN TP_IDADE = 2 THEN CAST(NU_IDADE_N / 12 AS INTEGER)
                                         ELSE 0 END) AS idade_calc, COUNT(*) as cnt
                            FROM casos_srag
                            WHERE BAIRRO_REF = ? AND CS_SEXO = ?{cond_temporal}
                            GROUP BY idade_calc
                            HAVING cnt > 0
                            ORDER BY idade_calc
                            """,
                            [bairro_raw, sexo] + params_temporal,
                        )
                        linhas = cur.fetchall()
                        abaixo = [r for r in linhas if r["idade_calc"] < idade]
                        acima = [r for r in linhas if r["idade_calc"] > idade]

                        # Vizinho imediatamente abaixo
                        if abaixo:
                            viz_inf = abaixo[-1]
                            claims.append(
                                ClaimTipada(
                                    entidade=f"{sexo_str} de {int(viz_inf['idade_calc'])} anos {prep_b}",
                                    metrica="casos_notificados",
                                    valor=int(viz_inf["cnt"]),
                                    periodo=periodo_extenso,
                                )
                            )
                        # Vizinho imediatamente acima
                        if acima:
                            viz_sup = acima[0]
                            claims.append(
                                ClaimTipada(
                                    entidade=f"{sexo_str} de {int(viz_sup['idade_calc'])} anos {prep_b}",
                                    metrica="casos_notificados",
                                    valor=int(viz_sup["cnt"]),
                                    periodo=periodo_extenso,
                                )
                            )

                    # Total municipal
                    meta = resultado.get("metadados") or {}
                    tot_snapshot = meta.get("snapshot_registros")
                    if tot_snapshot is None:
                        tot_snapshot = conn.execute("SELECT COUNT(*) FROM casos_srag").fetchone()[0]

                    if cond_temporal:
                        cur = conn.execute(
                            f"SELECT COUNT(*) FROM casos_srag WHERE 1=1{cond_temporal}",
                            params_temporal,
                        )
                        tot_mossoro_periodo = cur.fetchone()[0]
                        claims.append(
                            ClaimTipada(
                                entidade=f"total de Mossoró em {periodo_extenso}",
                                metrica="casos_notificados",
                                valor=tot_mossoro_periodo,
                                periodo=periodo_extenso,
                            )
                        )
                        claims.append(
                            ClaimTipada(
                                entidade="total histórico de Mossoró (2021 a 2025)",
                                metrica="casos_notificados",
                                valor=tot_snapshot,
                                periodo="2021 a 2025",
                            )
                        )
                    else:
                        claims.append(
                            ClaimTipada(
                                entidade="total de Mossoró",
                                metrica="casos_notificados",
                                valor=tot_snapshot,
                                periodo=periodo_extenso,
                            )
                        )
            except Exception as e:
                log.warning("Falha ao consultar vizinhança demográfica: %s", e)

    return FactPack(claims=claims, periodo_extenso=periodo_extenso, coorte=entidade_principal)
