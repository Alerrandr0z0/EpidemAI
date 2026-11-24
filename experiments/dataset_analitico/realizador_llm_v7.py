"""Gerenciador em lote de realização inline, validação pós-LLM e cache versionado (ADR-007 v1.1.7)."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any
import unicodedata
import warnings

try:  # POSIX
    import fcntl
except ImportError:  # pragma: no cover - plataformas sem fcntl
    fcntl = None  # type: ignore[assignment]
try:  # Windows
    import msvcrt
except ImportError:  # pragma: no cover
    msvcrt = None  # type: ignore[assignment]

from .alinhador_spans_v7 import (
    ResultadoAlinhamentoV7,
    SpecComponenteBlueprint,
    alinhar_marcadores_inline,
)
from .auditoria_vazamento_v7 import extrair_aberturas_proibidas
from .planejador_blueprints_v7 import BlueprintExemploV7
from .recursos_blueprint_v7 import (
    AGRAVOS_POR_NOME,
    ESTILOS_SUPERFICIE,
    EXPRESSOES_CONECTIVO_EXPLICITO_PROIBIDAS_IMPLICITA,
    PERFIS_AGRAVOS,
    SUBGRUPOS_CATALOGO,
    UFS_DISJUNTAS_POR_PAPEL,
    detectar_qualquer_local_texto,
    detectar_vazamento_local_texto,
)
from .tempo_canonico_v7 import validar_datas_texto_envelope

DEFAULT_MODEL_ID = "gemini-3.8-flash-high"

INSTRUCOES_BASE_PROMPT_REALIZACAO = (
    "Você é um redator especializado em vigilância epidemiológica brasileira (SINAN, SIVEP-Gripe, MS 2024).\n"
    "Para CADA blueprint abaixo, escreva português natural e fiel ao canal/estilo pedido:\n"
    "- telegrafico_chat / barra_busca_bi: 6–12 palavras diretas por componente (a frase inteira pode ser maior quando há vários componentes), estilo WhatsApp de plantão ou barra de busca BI; mantenha concisão extrema, parafraseie slots longos em versões curtas (ex.: 'VSR' em vez de 'vírus sincicial respiratório (VSR)'; 'notificações' ou 'casos' em vez de 'total absoluto de notificações'), sem pontes formais prolixas.\n"
    "- coloquial_tecnico: tom técnico informal de equipe de vigilância em campo.\n"
    "- formal_institucional: linguagem precisa de e-mail CIEVS / boletim SES.\n"
    "- indireto_eliptico_historico: o `historico` (1 turno curto de contexto) DEVE carregar obrigatoriamente pelo menos 1 slot real do blueprint (agravo, local ou período) omitido elipticamente na `pergunta_marcada` (com referência anafórica como 'desse agravo', 'nessa localidade', 'nesse período'); NUNCA gere histórico genérico desconectado dos dados pedidos, e em componentes `clarificar` com `referente_*_sem_ancora` ou `ausencia_slot`, o `historico` NUNCA pode fornecer o slot que deve ficar ausente ou sem âncora (ex.: nunca cite cidade/bairro/UF no `historico` nem no texto de outros componentes se houver `referente_local_sem_ancora`).\n"
    "- REGRAS DE MARCADORES: todos os componentes ficam em `pergunta_marcada` como `[[c0|texto]]`, `[[c1|texto]]`, etc.\n"
    "- Pontuação final (como `?`, `.`, `,`) SEMPRE fora de `]]`, ex.: `[[c0|taxa de SRAG em SP]]?`.\n"
    "- FRONTEIRAS SANEADAS (OBRIGATÓRIO): pontes anafóricas iniciais terminadas em vírgula (`com base nisso/nesse/nessa/no ranking/nos dois/três ...,`, `a partir disso/desse/dessa/desses/dos dois/três ...,`, `cruzando ambos/essas duas séries/os dois ...,`, `combinando ...,`, `somando ...,`, `juntando ...,`, `sobre tal universo/esse/essa ...,`, `dentro desse total/grupo/recorte/universo,`, `usando essa/esse/ambos ...,`, `quanto a eles/elas,`) e saudações/cortesias iniciais (`Olá,`, `Bom dia,`, `Boa tarde,`, `Boa noite,`, `Por favor,`, `Por gentileza,`) devem ficar SEMPRE FORA (imediatamente ANTES) de `[[cN|...]]` — ex. (quando `modo_relacao='explicita'`): `e, a partir desse levantamento, [[c1|qual a distribuição por faixa etária desses casos]]?`, NUNCA `[[c1|a partir desse levantamento, ...]]`. Verbos de comando imediatamente anteriores (`informe`, `levante`, `apure`, `verifique`, `obtenha`, `extraia`, `solicita-se`, `requer-se`, `requisita-se`, `quero saber`, `preciso saber`, `gostaria de saber`, `precisamos saber`, `certifique`, `veja`, `apure-se`, `junte-se`, `autue-se`, `solicite-se`) ficam SEMPRE DENTRO de `[[cN|...]]` (nunca soltos no intervalo antes de `[[cN|`).\n"
    "- Se `tem_preambulo=true`, inclua saudação/contexto curto FORA e ANTES do primeiro componente da frase (o de `ordem_discurso=0`).\n"
    "- A ordem dos marcadores na frase deve seguir `ordem_discurso` dos componentes (o de `ordem_discurso=0` aparece primeiro).\n"
    "- Se `ordem_discurso='reversa'` (só ocorre com `modo_relacao='explicita'`), coloque o componente com `ordem_discurso=0` ANTES do(s) pai(s) na frase, com catáfora explícita apontando para o pai posterior sem iniciar `[[cN|...]]` por ponte terminada em vírgula (ex.: `[[c2|qual foi a incidência cruzando os dois recortes detalhados a seguir]], considerando [[c0|...]] e [[c1|...]]?`).\n"
    "- MODO DE RELAÇÃO (`modo_relacao` quando `aridade >= 2`): em `'implicita'`, NÃO use conectivos explícitos de encadeamento (`com base nisso`, `a partir disso/desse/dessa`, `considerando esse resultado`, `e depois,`, `em seguida,`, `na sequência,`); se `depende_de` não for vazio, mantenha âncora anafórica sutil no interior do span (`esses casos`, `nesse recorte`, `desse grupo`). Em `'explicita'`, inclua marcador explícito de encadeamento em CADA componente dependente (quando há `depende_de`) ou coordenação (`e`, `além disso`, `também` quando independentes), mantendo fronteiras saneadas.\n"
    "- INDEPENDÊNCIA VS. DEPENDÊNCIA NO DAG: quando um componente tem `depende_de: []` em pergunta múltipla, redija-o de forma 100% autocontida (citando seu próprio agravo/tema e recorte) e SEM pronomes ou retomadas anafóricas que pareçam continuação de outro componente. Quando `depende_de` NÃO for vazio, ancore o texto claramente no(s) pai(s) listado(s) para que o componente não pareça autocontido.\n"
    "- ESTRELA VS. CADEIA LINEAR (PADRÃO B): observe rigorosamente a lista `depende_de`. Quando `c2` depende de `c0` (`depende_de: ['c0']`) e `c1` também depende de `c0` (`depende_de: ['c0']`) [topologia divergente/estrela], a anáfora de `c2` DEVE apontar diretamente para o referente original de `c0` (ex.: 'quanto a esse agravo inicial', 'para essa mesma patologia', 'nessa mesma localidade de c0'); NUNCA aponte `c2` para o resultado intermediário ou métrica apurada em `c1` (é proibido escrever 'a partir desse total', 'com base nesse número' em `c2` quando `c1` apurou uma quantidade e `c2.depende_de=['c0']`). Apenas encadeie sobre `c1` quando o blueprint declarar explicitamente `depende_de: ['c1']` [cadeia linear].\n"
    "- TOPOLOGIA CONVERGENTE (`len(depende_de) >= 2`): o componente sink DEVE referenciar e articular expressamente TODOS os pais listados em `depende_de` (sem omitir nenhum deles) com formulações VARIADAS (ex.: 'cruzando esses dois levantamentos...', 'sobre os casos confirmados de ambos os recortes...', 'combinando as apurações anteriores...', 'confrontando ambos os cenários...'), variando os conectivos e pontes para evitar fórmulas fixas repetitivas, e NUNCA deixando virar uma cláusula solta ou dependente de apenas um pai.\n"
    "- VARIAÇÃO DE CONECTIVOS E CORREÇÃO GRAMATICAL: varie naturalmente as coordenações e conectivos entre cláusulas ('além disso,', 'aproveitando,', 'também,', 'e,', ';', 'ademais,'); NUNCA vicie no conectivo repetitivo ', e também ' nem no padrão de vírgula dupla ', e, com base...'. Varie pontuação interna (`,` vs `;`) uniformemente em todas as classes sem concentrar `;` em `fora_escopo` ou `nao_respondível`. CORRIJA O VÍCIO AGRAMATICAL: NUNCA use a construção errada 'entre <A> a <B>' — escreva SEMPRE 'de <A> a <B>' ou 'entre <A> e <B>' (ex.: 'de agosto a setembro de 2023', 'entre 29/07/2023 e 26/08/2023').\n"
    "- EQUILÍBRIO SINTÁTICO E PONTUAÇÃO (`?` VS. `.`): distribua interrogativas terminadas em `?` e imperativas/declarativas terminadas em `.` de forma equilibrada entre TODAS as classes — em `executar`, varie ~50/50 entre perguntas com `?` ('Qual a taxa de...', 'Quantos casos...') e comandos com `.` ('Levante os óbitos...', 'Mostre a incidência...'); em `documental`, `clarificar` (ex.: 'Quero ver quanto variou...', 'Preciso checar a situação do sarampo.', 'Mostra esses dados restritos apenas a <5 e >=60 ao mesmo tempo.'), `nao_respondível` e `fora_escopo`, inclua ~40–50% de pedidos declarativos/imperativos terminados em `.` ('Me explica o critério de confirmação...', 'Detalha a definição de caso...', 'Preciso acompanhar como anda o sarampo...', 'Lista o CPF dos notificados...', 'Prescreve a conduta clínica para esse paciente.') para que a pontuação nunca separe classes.\n"
    "- TEMPO E ENVELOPE: use fielmente `slots.periodo` (e `data_referencia` somente quando o formato for relativo); NUNCA cite anos, SEs ou datas fora do envelope do papel. Ao usar `série semanal comparada ao ano anterior`, mantenha a expressão relativa \"ao ano anterior\" sem escrever explicitamente o número do ano anterior.\n"
    "- Em componentes `executar` sem `depende_de`, mencione explicitamente `slots.agravo` (ou seu alias conhecido), a métrica, o período e (quando presentes) local e subgrupo dentro do próprio span ou no `historico`.\n"
    "- Se `par_minimo_id` não for nulo, mantenha proximidade temática limpa com a decisão específica do componente.\n"
    "- CLAMBER FINO (AMBIGUIDADES E CONTRADIÇÕES):\n"
    "  * em `escopo_comparacao_ambiguo`: formule uma comparação naturalmente subespecificada sem fechar a métrica quantitativa (ex.: 'quanto mudou a hanseníase frente ao ano passado?', 'como ficou a dengue em relação ao trimestre anterior?', 'preciso ver quanto piorou a leptospirose nesse bimestre.'); NUNCA use termos com cara de relatório/painel pronto ('quadro comparativo', 'série semanal comparada ao ano anterior', 'comparativo de X nos últimos N dias frente ao ano anterior') e NUNCA escreva meta-rótulos robóticos ('sem dizer se quer em números absolutos ou percentual', 'sem especificar a base').\n"
    "  * em `indicador_vago`: formule pedido aberto sem indicador quantitativo definido (ex.: 'como anda a leptospirose em ...?', 'preciso acompanhar a situação do sarampo em ...', 'qual a situação da dengue em ...?'); NUNCA use expressões que soem como painel/relatório executável ('panorama epidemiológico geral', 'dados consolidados', 'quadro comparativo', 'resumo dos indicadores', 'me passa os dados de X').\n"
    "  * em `premissa_contraditoria` (`premissa_local_conflitante`): expresse uma contradição geográfica direta na hierarquia territorial atribuindo um município de uma UF autorizada do lote a OUTRA UF igualmente autorizada do mesmo lote (ex.: município da 1ª UF citado como pertencente à 2ª UF da lista de UFs autorizadas); NUNCA misture UFs fora da lista autorizada do lote, NUNCA use conflito de zona urbana/rural (incompatível com arboviroses sem CS_ZONA) e NUNCA formule como filtro válido de município de notificação vs. residência nem como regra condicional ('quando houver divergência...').\n"
    "  * em `premissa_contraditoria` (`premissa_faixa_conflitante`): expresse incompatibilidade simultânea impossível no mesmo indivíduo (ex.: 'casos exclusivamente em menores de 5 anos que tenham 60 anos ou mais ao mesmo tempo', 'apenas crianças < 5 anos e simultaneamente idosos >= 60 anos'); NUNCA escreva união aditiva válida como 'em <5 e >=60 anos'.\n"
    "  * em outras ambiguidades CLAMBER: respeite `tipo_ambiguidade`, `slot_ausente_ou_ambiguo`, `descricao_motivo` e `leituras_possiveis` (>= 2 interpretações quando presente) com formulação natural de usuário sem resolver a ambiguidade nem preencher o atributo omitido em `ausencia_slot`/`referente_*_sem_ancora`, evitando meta-rótulos robóticos (`ainda em aberto`, `ainda não definido`, `sem especificar`).\n"
    "- PROIBIÇÃO DE JARGÃO DE CATÁLOGO E PARÁFRASE NATURAL: em componentes `nao_respondível` e `fora_escopo`, parafraseie `descricao_motivo` no tom do canal em vez de copiar literalmente a descrição do catálogo; NUNCA use jargão interno do catálogo OOD como 'determinística', 'determinístico' ou 'previsão determinística exata' (prefira formulações realistas como 'número exato de casos previstos para 2028', 'estimativa cravada de infectados', 'total fechado para 2028'). Paráfraseie métricas e subgrupos naturalmente conforme o canal em vez de copiar rótulos longos ipsis litteris (ex.: 'total de casos' em vez de 'total absoluto de notificações'; use a sigla 'VSR' em vez de 'vírus sincicial respiratório (VSR)' em canais informais como whatsapp_plantao e barra_busca_bi).\n"
    "- Em `slots.local`: respeite a localidade sorteada (estado, município ou bairro). Quando `granularidade_local='bairro'` (ex.: `bairro Nova Betânia`), varie naturalmente entre `no bairro <Nome>` e `em <Nome>`; quando `granularidade_local='bairro_municipio'`, cite bairro e município (`no bairro <Bairro>, em <Município>` ou `em <Bairro>, <Município>`). NUNCA mencione UFs, municípios ou bairros de outros papéis.\n"
    "- Em componentes `documental`, fundamente estritamente em `tema_documental`/`ancora_manual.trecho_referencia` sem inventar agravo diferente e inclua `ancora_manual.idx_paragrafo` em `evidencias_citadas`.\n"
)

FORMATO_SAIDA_PROMPT = (
    "Responda SOMENTE com JSON válido no formato:\n"
    '{"itens": [{"blueprint_id": "...", "historico": [], "pergunta_marcada": "...", "evidencias_citadas": []}]}\n\n'
)

VERSAO_SERIALIZACAO_SPEC = "spec_prompt_v4"


def calcular_prompt_hash_instrucoes(instrucoes: str | None = None) -> str:
    """SHA-256 canônico de instruções + formato de saída + versão da serialização."""
    texto = instrucoes if instrucoes is not None else INSTRUCOES_BASE_PROMPT_REALIZACAO
    canon = unicodedata.normalize("NFC", "\n".join((texto, FORMATO_SAIDA_PROMPT, VERSAO_SERIALIZACAO_SPEC)))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ConfigValidacaoRealizacao:
    """Chaves de calibração das validações pós-alinhamento."""

    checar_presenca_slots_executar: bool = True
    checar_ausencia_slots_clarificar: bool = True
    checar_modo_relacao_explicita: bool = False
    checar_anafora_implicita: bool = False
    checar_ordem_discurso: bool = False
    checar_metarotulos_e_jargao: bool = False
    checar_fidelidade_agravo_nao_executar: bool = False
    checar_fidelidade_periodo: bool = False
    slots_presenca_obrigatoria: tuple[str, ...] = ("agravo",)
    slots_ausencia_clarificar: tuple[str, ...] = ("periodo", "agravo")


CONFIG_VALIDACAO_PADRAO = ConfigValidacaoRealizacao()

CONFIG_VALIDACAO_PILOTO = ConfigValidacaoRealizacao(
    checar_presenca_slots_executar=True,
    checar_ausencia_slots_clarificar=True,
    checar_modo_relacao_explicita=True,
    checar_anafora_implicita=False,
    checar_ordem_discurso=True,
    checar_metarotulos_e_jargao=True,
    checar_fidelidade_agravo_nao_executar=True,
    checar_fidelidade_periodo=True,
    slots_presenca_obrigatoria=("agravo", "metrica", "periodo", "local", "subgrupo"),
    slots_ausencia_clarificar=("periodo", "agravo", "local", "metrica", "subgrupo"),
)

# --------------------------------------------------------------------------------------
# Normalização e léxicos
# --------------------------------------------------------------------------------------

_RE_MARCADOR_INLINE = re.compile(r"\[\[c\d+\|(.*?)\]\]", flags=re.DOTALL)
_RE_ANO_MENCIONADO = re.compile(r"\b(20\d{2})\b")
_RE_NAO_ALNUM = re.compile(r"[^0-9a-z]+")
_RE_TB_SIGLA_MAIUSCULA = re.compile(r"\bTB\b")
_RE_TB_CONTEXTO_DOENCA = re.compile(r"\b(?:de|por|com|sobre|para|contra)\s+tb\b|\btb\s+pulmonar\b")


def _sem_acentos_lower(texto: str) -> str:
    base = unicodedata.normalize("NFD", str(texto))
    return "".join(c for c in base if unicodedata.category(c) != "Mn").lower()


def _normalizar_frase(texto: str) -> str:
    """Minúsculas, sem acentos, pontuação → espaço, espaços colapsados."""
    return _RE_NAO_ALNUM.sub(" ", _sem_acentos_lower(texto)).strip()


def _contem_frase(texto_norm: str, frase_norm: str) -> bool:
    return bool(frase_norm) and f" {frase_norm} " in f" {texto_norm} "


def _strip_marcadores_inline(texto: str) -> str:
    return _RE_MARCADOR_INLINE.sub(r"\1", unicodedata.normalize("NFC", texto))


def _compilar(padroes: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p) for p in padroes)


_RE_MARCADORES_DEPENDENCIA = _compilar((
    r"\bcom base (?:n|d)\w*", r"\ba partir d\w+", r"\bconsiderando\b", r"\bem seguida\b", r"\bna sequencia\b",
    r"\be depois\b", r"\bdepois d(?:isso|esse|essa|esses|essas|aquilo)\b", r"\bcruzando\b", r"\bcombinando\b", r"\bsomando\b",
    r"\bjuntando\b", r"\busando (?:ess[ea]s?|amb[oa]s)\b", r"\bdentro d(?:ess[ea]s?)\b",
    r"\bquanto a (?:eles|elas)\b", r"\bsobre (?:tal|tais|ess[ea]s?|est[ea]s?)\b", r"\ba seguir\b",
    r"\bem funcao d\w+", r"\bpartindo d\w+", r"\bbaseando se\b", r"\bja que\b",
    r"\bcom isso\b", r"\bdiante d(?:isso|esse|essa|esses|essas|aquilo)\b", r"\bportanto\b",
    r"\bsendo assim\b", r"\bdesse modo\b", r"\bnesse sentido\b",
    r"\bconfrontando\b", r"\brelacionando\b", r"\bquanto a ess[ea]\b", r"\bpara ess[ea] mesma\b",
    r"\bvoltando (?:a|ao|as|aos)\b", r"\bretomando\b",
))
_RE_MARCADORES_COORDENACAO = _compilar((
    r"\be\b", r"\balem disso\b", r"\btambem\b", r"\baproveitando\b", r"\bainda\b", r"\bbem como\b",
    r"\bpor outro lado\b", r"\bparalelamente\b", r"\bmas\b", r"\bquanto a\b", r"\be sobre\b",
))
_RE_MARCADORES_COORDENACAO_FORTES = _compilar((
    r"\balem disso\b", r"\btambem\b", r"\baproveitando\b", r"\bainda\b", r"\bbem como\b",
    r"\bpor outro lado\b", r"\bparalelamente\b", r"\bquanto a\b", r"\be sobre\b",
))
_RE_ANAFORA = re.compile(
    r"\b(?:dess[aeo]s?|ness[aeo]s?|nest[aeo]s?|dest[aeo]s?|diss[o]|niss[o]|ess[aeo]s?|est[aeo]s?|aquel[ea]s?|"
    r"daquel[ea]s?|naquel[ea]s?|del[ea]s?|nel[ea]s?|mesm[oa]s?|ambos|ambas|eles|elas|"
    r"citad[oa]s?|mencionad[oa]s?|referid[oa]s?|anteriores|acima|tal|tais|seguintes)\b",
)

_PISTAS_METRICA: dict[str, tuple[str, ...]] = {
    _sem_acentos_lower(k): v
    for k, v in {
        "total absoluto de notificações": (r"notifica", r"total", r"quantos", r"quantas", r"quantidade", r"casos", r"numero de"),
        "número de óbitos confirmados": (r"obito", r"morte", r"morr", r"falec", r"letal"),
        "taxa de mortalidade por 100 mil habitantes": (r"mortalidade", r"100 ?mil", r"100 ?000", r"cem mil"),
        "incidência acumulada": (r"incidencia",),
        "mediana de dias entre sintomas e coleta": (r"mediana", r"dias", r"tempo", r"coleta", r"intervalo"),
        "distribuição por faixa etária": (r"faixa", r"idade", r"etaria", r"distribuicao", r"perfil"),
        "série semanal comparada ao ano anterior": (r"semanal", r"serie", r"ano anterior", r"mesmo periodo", r"evolucao", r"comparad"),
        "percentual de encerramento oportuno em 60 dias": (r"encerr", r"60 dias", r"oportun", r"percentual", r"proporcao"),
        "taxa de letalidade hospitalar": (r"letalidade", r"hospitalar"),
        "proporção de internações em UTI": (r"\buti\b", r"internac", r"proporcao", r"intensiv"),
        "taxa de positividade em RT-PCR": (r"positividade", r"pcr", r"positiv"),
        "excesso de internações respiratórias": (r"excesso", r"internac"),
    }.items()
}

_STOPWORDS_SUBGRUPO: frozenset[str] = frozenset({
    "pessoas", "pacientes", "casos", "populacao", "membros", "doenca", "cronica", "confirmados",
    "tratados", "residentes", "vinculados", "vivendo", "evoluiram", "relacionados", "para", "pelo",
    "pela", "pelos", "pelas", "como", "entre", "sobre", "acima", "mais", "menos", "anos", "dias",
    "ultima", "dose", "fase", "tipo", "leito", "contato", "direto", "possivel", "criterio", "sexo",
    "ensino", "zona", "dengue", "chikungunya", "covid", "influenza", "sars", "cov", "subtipo",
    "sorotipo", "variante", "municipio",
})

_OVERRIDES_PISTAS_SUBGRUPO: dict[str, tuple[str, ...]] = {
    _sem_acentos_lower(k): v
    for k, v in {
        "pessoas do sexo masculino": (r"\bmasculin", r"\bhomens\b"),
        "pessoas do sexo feminino": (r"\bfeminin", r"\bmulheres\b"),
        "menores de 1 ano": (r"menor(?:es)? de 1", r"menos de 1", r"lactent", r"\b1 ano\b"),
        "crianças de 1 a 4 anos": (r"1 a 4", r"1 4 anos", r"crianc"),
        "crianças menores de 5 anos": (r"crianc", r"menor(?:es)? de 5", r"menos de 5", r"pediatr", r"\b5 anos\b"),
        "crianças de 5 a 11 anos": (r"5 a 11", r"5 11", r"crianc"),
        "adolescentes de 12 a 17 anos": (r"adolescen", r"12 a 17", r"12 17"),
        "adultos de 18 a 59 anos": (r"adult", r"18 a 59", r"18 59"),
        "idosos acima de 60 anos": (r"idos", r"\b60\b", r"terceira idade"),
        "idosos com 80 anos ou mais": (r"idos", r"\b80\b", r"octogenar"),
        "população preta": (r"pret[oa]s?\b", r"negr[oa]s?\b"),
        "pessoas sem escolaridade": (r"sem escolar", r"analfabet"),
        "gestantes": (r"gestan", r"gravid"),
        "gestantes no 1º trimestre": (r"1[o]? trimestre", r"primeiro trimestre", r"gestan"),
        "gestantes no 2º trimestre": (r"2[o]? trimestre", r"segundo trimestre", r"gestan"),
        "gestantes no 3º trimestre": (r"3[o]? trimestre", r"terceiro trimestre", r"gestan"),
        "puérperas até 45 dias pós-parto": (r"puerper", r"pos parto"),
        "pacientes com comorbidades cardiovasculares": (r"cardio", r"comorbid"),
        "pessoas vivendo com imunossupressão": (r"imunossup", r"imunodepr", r"imunocomprom"),
        "casos hospitalizados em leito de UTI": (r"\buti\b", r"intensiv", r"hospitaliz"),
        "pacientes em suporte ventilatório invasivo": (r"ventilat", r"invasiv", r"intubad"),
        "pacientes em suporte ventilatório não invasivo": (r"ventilat", r"nao invasiv"),
        "profissionais de saúde": (r"profission", r"trabalhador", r"saude"),
        "casos de dengue com sorotipo DENV-1": (r"denv ?1", r"sorotipo 1"),
        "casos de dengue com sorotipo DENV-2": (r"denv ?2", r"sorotipo 2"),
        "casos de dengue com sorotipo DENV-3": (r"denv ?3", r"sorotipo 3"),
        "casos de dengue com sorotipo DENV-4": (r"denv ?4", r"sorotipo 4"),
        "casos de influenza A subtipo H1N1pdm09": (r"h1n1",),
        "casos de influenza A subtipo H3N2": (r"h3n2",),
        "casos de variante Ômicron de SARS-CoV-2": (r"omicron",),
    }.items()
}


def _construir_pistas_subgrupo() -> dict[str, tuple[str, ...]]:
    mapa: dict[str, tuple[str, ...]] = dict(_OVERRIDES_PISTAS_SUBGRUPO)
    for sg in SUBGRUPOS_CATALOGO:
        chave = _sem_acentos_lower(sg.texto)
        if chave in mapa:
            continue
        toks = [t for t in _normalizar_frase(sg.texto).split() if len(t) >= 4 and t not in _STOPWORDS_SUBGRUPO]
        pistas = tuple(rf"\b{re.escape(t[:6])}" for t in dict.fromkeys(toks))
        if pistas:
            mapa[chave] = pistas
    return mapa


_PISTAS_SUBGRUPO: dict[str, tuple[str, ...]] = _construir_pistas_subgrupo()

_RE_METRICA_FORTE = re.compile(
    r"\b(?:mortalidade|letalidade|incidencia|obitos?|mediana|positividade|encerramento|excesso)\b",
)
_RE_SUBGRUPO_FORTE = re.compile(
    r"\b(?:sexo masculino|sexo feminino|idosos?|criancas?|adolescentes?|gestantes?|puerperas?|"
    r"indigenas?|quilombolas?|imunossuprimidos?|imunossupressao|cardiovasculares?|diabet(?:es|icos?)|"
    r"asmaticos?|obesidade|obesos?|tabagistas?|zona rural|zona urbana|periurbana|"
    r"profissionais de saude|ensino fundamental|ensino medio|ensino superior|analfabetos?|"
    r"vacinados?|autoctones?|importados?|nosocomiais?|suporte ventilatorio)\b",
)

_UFS_EXCETO_SE = "AC|AL|AM|AP|BA|CE|DF|ES|GO|MA|MG|MS|MT|PA|PB|PE|PI|PR|RJ|RN|RO|RR|RS|SC|SP|TO"
_RE_UF_SIGLA_CONTEXTO = re.compile(
    rf"(?:\b(?i:em|no|na|nos|nas|de|do|da|para|pra)\s+|/)(?:(?:{_UFS_EXCETO_SE})\b|SE\b(?!\s*[-/]?\s*0*\d{{1,2}}\b))",
)
_RE_ESTADO_NOME = re.compile(
    r"\b(?:acre|alagoas|amapa|amazonas|bahia|ceara|distrito federal|espirito santo|goias|maranhao|"
    r"mato grosso(?: do sul)?|minas gerais|paraiba|parana|pernambuco|piaui|rio de janeiro|"
    r"rio grande do (?:norte|sul)|rondonia|roraima|santa catarina|sao paulo|sergipe|tocantins|brasil)\b",
)
_RE_PARA_ESTADO = re.compile(r"\bPará\b")

_RE_PERIODO_EXPLICITO_CLAR = re.compile(
    r"\b20\d{2}\b"
    r"|\b(?:SE|semanas?\s+epidemiol[oó]gicas?)\s*0*\d{1,2}\b"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
    r"|(?:\bdia\s+|\b(?:em|desde|at[eé]|entre|de|a)\s+)\d{1,2}/\d{1,2}\b(?!\s+(?:d[oa]s?)\b)(?!/)"
    r"|\b(?:em|de|desde|at[eé]|durante|para|no\s+m[eê]s\s+de)\s+(?:janeiro|fevereiro|mar[çc]o|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro)\b"
    r"|\b(?:[1-4][ºo°]?|primeiro|segundo|terceiro|quarto)\s+(?:trimestres?|semestres?)\b",
    flags=re.IGNORECASE,
)
_RE_24_7 = re.compile(r"\b24\s*/\s*7\b")
_RE_DATA_BARRA_RAW = re.compile(r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b(?!\s+(?:d[oa]s?)\b)")
_RE_PERIODO_RELATIVO_CLAR = re.compile(
    r"\b(?:ultim[oa]s?\s+(?:\d+\s+)?(?:dias?|semanas?|mes|meses|anos?|trimestres?|semestres?)"
    r"|(?:mes|ano|semana|trimestre|semestre)\s+passad[oa]|(?:este|esse|neste|nesse)\s+(?:mes|ano|trimestre|semestre))\b",
)
_RE_TEMPO_PRESENCA = re.compile(
    r"\b(?:20\d{2}|se \d{1,2}|semanas? epidemiologicas?|semanas?|meses|janeiro|fevereiro|marco|abril|maio|junho|julho|"
    r"agosto|setembro|outubro|novembro|dezembro|trimestre|semestre|bimestre|quadrimestre|ultim[oa]s?|passad[oa]s?|"
    r"ano anterior|anterior|corrente|atual|hoje|ontem)\b",
)
_RE_METAROTULO_OU_JARGAO_PROIBIDO = re.compile(
    r"\b(?:sem recorte de periodo|sem recorte temporal|sem especificar(?: o| a)?|"
    r"ainda em aberto|ainda nao definido|sem dizer se quer|"
    r"previsao deterministica|deterministic[oa]s?)\b",
)
_AGRAVOS_RESPIRATORIOS_GRUPO: frozenset[str] = frozenset(
    {"SRAG", "influenza A", "COVID-19", "vírus sincicial respiratório (VSR)"},
)
_MESES_NOMES_NORM: tuple[tuple[str, str], ...] = (
    ("janeiro", "jan"),
    ("fevereiro", "fev"),
    ("marco", "mar"),
    ("abril", "abr"),
    ("maio", "mai"),
    ("junho", "jun"),
    ("julho", "jul"),
    ("agosto", "ago"),
    ("setembro", "set"),
    ("outubro", "out"),
    ("novembro", "nov"),
    ("dezembro", "dez"),
)
_ORDINAIS_TEXTO: dict[int, tuple[str, ...]] = {
    1: ("1", "1o", "primeiro", "q1"),
    2: ("2", "2o", "segundo", "q2"),
    3: ("3", "3o", "terceiro", "q3"),
    4: ("4", "4o", "quarto", "q4"),
}
_RE_SE_NUMEROS = re.compile(
    r"\b(?:se|semanas?(?:\s+epidemiologicas?)?)\s*0*(\d{1,2})"
    r"(?:\s*(?:a|e|ate|as?)\s*(?:(?:se|semanas?(?:\s+epidemiologicas?)?)\s*)?0*(\d{1,2}))?\b",
)
_MAPA_ORDINAIS_NORMA: dict[str, int] = {
    tok: num for num, toks in _ORDINAIS_TEXTO.items() for tok in toks
}


def _periodo_explicito(raw: str, norm: str) -> bool:
    sem_24_7 = _RE_24_7.sub(" ", raw)
    return bool(_RE_PERIODO_EXPLICITO_CLAR.search(sem_24_7) or _RE_PERIODO_RELATIVO_CLAR.search(norm))


def _tem_mencao_temporal(raw: str, norm: str) -> bool:
    sem_24_7 = _RE_24_7.sub(" ", raw)
    return bool(_RE_TEMPO_PRESENCA.search(norm) or _RE_DATA_BARRA_RAW.search(sem_24_7))


# --------------------------------------------------------------------------------------
# Lotes e prompt
# --------------------------------------------------------------------------------------


def _validar_entrada_lotes(
    blueprints: list[BlueprintExemploV7],
    tamanho_lote: int,
) -> dict[str, list[BlueprintExemploV7]]:
    if tamanho_lote < 1:
        raise ValueError(f"tamanho_lote deve ser >= 1; recebido {tamanho_lote}")
    papeis = {bp.papel for bp in blueprints}
    if len(papeis) > 1:
        raise ValueError(f"lote misturando papéis distintos é proibido: {sorted(papeis)}")
    ids = [bp.blueprint_id for bp in blueprints]
    if len(ids) != len(set(ids)):
        dup = sorted(i for i, c in Counter(ids).items() if c > 1)
        raise ValueError(f"blueprint_id duplicado na entrada: {dup[:5]}")
    membros_por_par: dict[str, list[BlueprintExemploV7]] = defaultdict(list)
    for bp in blueprints:
        if bp.par_minimo_id is not None:
            membros_por_par[bp.par_minimo_id].append(bp)
    for pid, membros in membros_por_par.items():
        if len(membros) != 2:
            raise ValueError(f"par mínimo {pid!r} incompleto na entrada ({len(membros)} membro(s))")
    return membros_por_par


def _agrupar_unidades_pendentes(
    pendentes: list[BlueprintExemploV7],
    membros_por_par: dict[str, list[BlueprintExemploV7]],
) -> list[list[BlueprintExemploV7]]:
    unidades: list[list[BlueprintExemploV7]] = []
    pares_alocados: set[str] = set()
    for bp in pendentes:
        if bp.par_minimo_id is None:
            unidades.append([bp])
        elif bp.par_minimo_id not in pares_alocados:
            pares_alocados.add(bp.par_minimo_id)
            unidades.append(list(membros_por_par[bp.par_minimo_id]))
    return unidades


def preparar_lotes_realizacao(
    blueprints: list[BlueprintExemploV7],
    *,
    tamanho_lote: int = 20,
    ja_realizados_ids: set[str] | None = None,
) -> list[list[BlueprintExemploV7]]:
    """Agrupa blueprints de um único papel em lotes anti-429 sem separar pares mínimos."""
    membros_por_par = _validar_entrada_lotes(blueprints, tamanho_lote)
    vistos = set(ja_realizados_ids) if ja_realizados_ids else set()
    for membros in membros_por_par.values():
        membros_ids = {m.blueprint_id for m in membros}
        if not membros_ids.issubset(vistos):
            vistos.difference_update(membros_ids)

    pendentes = [bp for bp in blueprints if bp.blueprint_id not in vistos]
    if not pendentes:
        return []
    unidades = _agrupar_unidades_pendentes(pendentes, membros_por_par)
    lotes: list[list[BlueprintExemploV7]] = []
    lote_atual: list[BlueprintExemploV7] = []
    for unidade in unidades:
        if lote_atual and len(lote_atual) + len(unidade) > tamanho_lote:
            lotes.append(lote_atual)
            lote_atual = []
        lote_atual.extend(unidade)
    if lote_atual:
        lotes.append(lote_atual)
    return lotes


def _preparar_slots_prompt(slots: dict[str, Any], *, incluir_dct: bool) -> dict[str, Any]:
    copia = {k: v for k, v in slots.items() if k not in {"cenario_canonico_id", "ano_referencia"}}
    if not incluir_dct:
        copia.pop("data_referencia", None)
        if isinstance(copia.get("periodo_canonico"), dict):
            copia["periodo_canonico"] = {
                k: v for k, v in copia["periodo_canonico"].items() if k != "data_referencia"
            }
    return copia


def _montar_bloco_ufs_lote(papel: str) -> str:
    ufs = UFS_DISJUNTAS_POR_PAPEL.get(papel, ())
    if not ufs:
        return ""
    return (
        f"\nUFS AUTORIZADAS NESTE LOTE ({papel}): {', '.join(ufs)}. "
        "Use UFs/municípios desta lista SOMENTE quando o blueprint trouxer `slots.local` ou "
        "`motivo_ambiguo='premissa_local_conflitante'`; NUNCA injete UF ou município em "
        "`localidade_ambigua`, `referente_local_sem_ancora` ou `ausencia_slot` de local, e NUNCA cite UFs fora desta lista.\n"
    )


def montar_prompt_lote_realizacao(
    lote: list[BlueprintExemploV7],
    *,
    aberturas_proibidas: list[str] | None = None,
    teto_exemplos_proibidos: int = 20,
) -> str:
    """Constroi prompt em lote que força diversidade estilística, comprimentos variados e [[cN|...]] em NFC."""
    if not lote:
        raise ValueError("lote vazio para montagem de prompt")
    if len({bp.papel for bp in lote}) > 1:
        raise ValueError("lote contém múltiplos papéis distintos")
    proibidas = list(aberturas_proibidas or [])[:teto_exemplos_proibidos]
    especificacoes = []
    for bp in lote:
        usa_relativo = any(
            isinstance(c.slots.get("periodo_canonico"), dict)
            and c.slots["periodo_canonico"].get("formato") == "relativo"
            for c in bp.componentes
        )
        item_spec: dict[str, Any] = {
            "blueprint_id": bp.blueprint_id,
            "estilo": bp.estilo,
            "canal": bp.canal,
            "densidade_slots": bp.densidade_slots,
            "tem_preambulo": bp.tem_preambulo,
            "tem_historico": bp.tem_historico,
            "modo_relacao": bp.modo_relacao,
            "ordem_discurso": "reversa" if bp.eh_ordem_reversa else "direta",
            "par_minimo_id": bp.par_minimo_id,
            "componentes": [
                {
                    "id": c.id,
                    "decisao": c.decisao,
                    "depende_de": c.depende_de,
                    "ordem_discurso": c.ordem_discurso,
                    "tem_anafora": c.tem_anafora,
                    "slots": _preparar_slots_prompt(c.slots, incluir_dct=usa_relativo),
                }
                for c in bp.componentes
            ],
        }
        if usa_relativo:
            item_spec["data_referencia"] = bp.data_referencia
        especificacoes.append(item_spec)

    bloco_ufs = _montar_bloco_ufs_lote(lote[0].papel)
    bloco_proib = (
        f"\nEXPRESSÕES INICIAIS PROIBIDAS NESTE LOTE (NÃO inicie nenhuma frase com elas): {json.dumps(proibidas, ensure_ascii=False)}\n"
        if proibidas
        else "\nVarie TODAS as aberturas dentro deste lote (nenhuma frase pode começar com as mesmas 2 palavras).\n"
    )
    instrucao = (
        INSTRUCOES_BASE_PROMPT_REALIZACAO
        + bloco_ufs
        + f"{bloco_proib}\n"
        + FORMATO_SAIDA_PROMPT
        + f"BLUEPRINTS:\n{json.dumps(especificacoes, ensure_ascii=False, separators=(',', ':'))}"
    )
    return unicodedata.normalize("NFC", instrucao)


# --------------------------------------------------------------------------------------
# Validações pré-alinhamento
# --------------------------------------------------------------------------------------


def _anos_extras_blueprint(bp: BlueprintExemploV7) -> set[int]:
    extras: set[int] = set()
    for c in bp.componentes:
        if c.decisao in {"nao_respondível", "nao_respondivel", "fora_escopo"}:
            desc = str(c.slots.get("descricao_motivo", ""))
            for m in _RE_ANO_MENCIONADO.findall(desc):
                extras.add(int(m))
    return extras


def _checar_vazamento_temporal(
    bp: BlueprintExemploV7,
    perg_limpa: str,
    hist_raw: list[str],
) -> str | None:
    anos_extras = _anos_extras_blueprint(bp)
    permitir_manual_2024 = any(c.decisao == "documental" for c in bp.componentes)
    for txt in (perg_limpa, *hist_raw):
        if (
            validar_datas_texto_envelope(
                txt,
                bp.papel,
                anos_extras_permitidos=anos_extras,
                permitir_ano_manual_2024=permitir_manual_2024,
            )
            is not None
        ):
            return "VAZAMENTO_TEMPORAL_PAPEL"
    return None


def _checar_modo_relacao_implicita(bp: BlueprintExemploV7, perg_limpa: str) -> str | None:
    if bp.aridade < 2 or bp.modo_relacao != "implicita":
        return None
    norm = _normalizar_frase(perg_limpa)
    if any(_contem_frase(norm, _normalizar_frase(expr)) for expr in EXPRESSOES_CONECTIVO_EXPLICITO_PROIBIDAS_IMPLICITA):
        return "CONECTIVO_EXPLICITO_EM_IMPLICITA"
    return None


def _checar_evidencias_blueprint(ev_raw: Any, bp: BlueprintExemploV7) -> tuple[str | None, list[int]]:
    if not isinstance(ev_raw, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in ev_raw):
        return "EVIDENCIAS_TIPO_INVALIDO", []
    ancoras_bp = {
        int(c.slots["ancora_manual"]["idx_paragrafo"])
        for c in bp.componentes
        if c.decisao == "documental"
        and isinstance(c.slots.get("ancora_manual"), dict)
        and "idx_paragrafo" in c.slots["ancora_manual"]
    }
    if not ancoras_bp:
        return ("EVIDENCIAS_SEM_COMPONENTE_DOCUMENTAL", []) if ev_raw else (None, [])
    if set(ev_raw) != ancoras_bp:
        return "EVIDENCIA_FORA_BLUEPRINT", []
    return None, list(dict.fromkeys(ev_raw))


def _checar_evidencias_e_vazamento(
    resp: dict[str, Any],
    bp: BlueprintExemploV7,
    perg_raw: str,
    hist_raw: list[str],
) -> tuple[str | None, list[int]]:
    erro_ev, ev_cit = _checar_evidencias_blueprint(resp.get("evidencias_citadas", []), bp)
    if erro_ev is not None:
        return erro_ev, []
    locais_bp = tuple(
        str(c.slots["local"])
        for c in bp.componentes
        if isinstance(c.slots.get("local"), str) and str(c.slots["local"]).strip()
    )
    perg_limpa = _strip_marcadores_inline(perg_raw)
    if any(
        detectar_vazamento_local_texto(t, bp.papel, locais_permitidos=locais_bp) is not None
        for t in (perg_limpa, *hist_raw)
    ):
        return "VAZAMENTO_LEXICAL_PAPEL", []
    erro_temp = _checar_vazamento_temporal(bp, perg_limpa, hist_raw)
    if erro_temp is not None:
        return erro_temp, []
    erro_modo = _checar_modo_relacao_implicita(bp, perg_limpa)
    if erro_modo is not None:
        return erro_modo, []
    return None, ev_cit


def _validar_estrutura_resposta_llm(
    resp: Any,
    bp: BlueprintExemploV7,
) -> tuple[str | None, list[str], list[int]]:
    if not isinstance(resp, dict):
        return "TIPO_RESPOSTA_INVALIDO", [], []
    perg_raw = resp.get("pergunta_marcada")
    if not isinstance(perg_raw, str):
        return "PERGUNTA_TIPO_INVALIDO", [], []
    if not perg_raw.strip():
        return "PERGUNTA_VAZIA", [], []
    escl = resp.get("esclarecimento")
    if escl is not None and not isinstance(escl, (str, dict)):
        return "ESCLARECIMENTO_TIPO_INVALIDO", [], []

    hist_raw = resp.get("historico", [])
    if not isinstance(hist_raw, list) or not all(isinstance(h, str) and bool(h.strip()) for h in hist_raw):
        return "HISTORICO_TIPO_INVALIDO", [], []
    if bool(hist_raw) != bp.tem_historico:
        return "HISTORICO_INCOERENTE", [], []

    erro_ev, ev_cit = _checar_evidencias_e_vazamento(resp, bp, perg_raw, hist_raw)
    if erro_ev is not None:
        return erro_ev, [], []
    return None, [unicodedata.normalize("NFC", h) for h in hist_raw], ev_cit


# --------------------------------------------------------------------------------------
# Validações pós-alinhamento
# --------------------------------------------------------------------------------------


def _componentes_na_pergunta(anotacao: Any) -> list[tuple[str, int | None, int | None, str]]:
    saida: list[tuple[str, int | None, int | None, str]] = []
    for comp in anotacao.componentes:
        tr = getattr(comp, "trecho", None)
        fonte = getattr(tr, "fonte", "pergunta")
        if str(getattr(fonte, "value", fonte)) != "pergunta":
            continue
        saida.append((str(comp.id), getattr(tr, "inicio", None), getattr(tr, "fim", None), str(getattr(tr, "texto", ""))))
    return saida


def _checar_ordem_discurso(bp: BlueprintExemploV7, anotacao: Any) -> str | None:
    comps_p = _componentes_na_pergunta(anotacao)
    if len(comps_p) != len(bp.componentes) or any(ini is None for _c, ini, _f, _t in comps_p):
        return "ORDEM_DISCURSO_INCOERENTE"
    observada = [cid for cid, ini, _f, _t in sorted(comps_p, key=lambda t: int(t[1] or 0))]
    esperada = [c.id for c in sorted(bp.componentes, key=lambda c: c.ordem_discurso)]
    return None if observada == esperada else "ORDEM_DISCURSO_INCOERENTE"


def _intervalos_entre_componentes(anotacao: Any) -> list[str] | None:
    comps_p = _componentes_na_pergunta(anotacao)
    if len(comps_p) < 2 or any(ini is None or fim is None for _c, ini, fim, _t in comps_p):
        return None
    ordenados = sorted(comps_p, key=lambda t: int(t[1] or 0))
    pergunta = str(anotacao.entrada.pergunta)
    return [pergunta[int(ant[2] or 0) : int(prox[1] or 0)] for ant, prox in zip(ordenados, ordenados[1:], strict=False)]


def _checar_modo_relacao_estrutural(
    bp: BlueprintExemploV7,
    anotacao: Any,
    config: ConfigValidacaoRealizacao,
) -> str | None:
    if bp.aridade < 2 or bp.modo_relacao is None:
        return None
    ids_dep = {c.id for c in bp.componentes if c.depende_de}
    if bp.modo_relacao == "implicita":
        if not config.checar_anafora_implicita:
            return None
        for cid, _ini, _fim, txt in _componentes_na_pergunta(anotacao):
            if cid in ids_dep and not _RE_ANAFORA.search(_normalizar_frase(txt)):
                return "ANAFORA_AUSENTE_EM_DEPENDENTE"
        return None
    if bp.modo_relacao == "explicita" and config.checar_modo_relacao_explicita:
        if ids_dep:
            comps_p = _componentes_na_pergunta(anotacao)
            if any(ini is None or fim is None for _c, ini, fim, _t in comps_p):
                return "CONECTIVO_EXPLICITO_AUSENTE"
            ordenados = sorted(comps_p, key=lambda t: int(t[1] or 0))
            pergunta = str(anotacao.entrada.pergunta)
            vistos_dep: set[str] = set()
            for idx_pos, (cid, ini, fim, txt) in enumerate(ordenados):
                if cid not in ids_dep:
                    continue
                vistos_dep.add(cid)
                prev_fim = int(ordenados[idx_pos - 1][2] or 0) if idx_pos > 0 else 0
                gap_ant = pergunta[prev_fim : int(ini or 0)]
                partes = [gap_ant, txt]
                if bp.eh_ordem_reversa and idx_pos + 1 < len(ordenados):
                    next_ini = int(ordenados[idx_pos + 1][1] or len(pergunta))
                    partes.append(pergunta[int(fim or 0) : next_ini])
                loc_norm = _normalizar_frase(" ".join(partes))
                if not any(r.search(loc_norm) for r in _RE_MARCADORES_DEPENDENCIA):
                    return "CONECTIVO_EXPLICITO_AUSENTE"
            return None if vistos_dep == ids_dep else "CONECTIVO_EXPLICITO_AUSENTE"
        norm = _normalizar_frase(str(anotacao.entrada.pergunta))
        if any(r.search(norm) for r in _RE_MARCADORES_COORDENACAO_FORTES):
            return None
        gaps = _intervalos_entre_componentes(anotacao)
        ok_gap = bool(
            gaps
            and any(r.search(_normalizar_frase(g)) for g in gaps if g.strip() for r in _RE_MARCADORES_COORDENACAO),
        )
        return None if ok_gap else "CONECTIVO_EXPLICITO_AUSENTE"
    return None


def _texto_menciona_agravo(texto: str, aliases: tuple[str, ...], nome_agravo: str) -> bool:
    t_low = _sem_acentos_lower(texto)
    cands = [_sem_acentos_lower(al) for al in aliases]
    if nome_agravo == "COVID-19":
        cands.append("covid")
    if any(re.search(rf"\b{re.escape(al)}\b", t_low) for al in cands):
        return True
    if nome_agravo == "tuberculose pulmonar":
        return bool(_RE_TB_SIGLA_MAIUSCULA.search(texto) or _RE_TB_CONTEXTO_DOENCA.search(t_low))
    return False


def _texto_menciona_algum_agravo(texto: str) -> bool:
    return any(_texto_menciona_agravo(texto, p.aliases_busca, p.nome) for p in PERFIS_AGRAVOS)


def _escopo_componente(
    bp: BlueprintExemploV7,
    comp: Any,
    anotacao: Any,
    *,
    incluir_historico_em_multi: bool = True,
) -> tuple[str, str]:
    historico = [str(h) for h in anotacao.entrada.historico]
    if bp.aridade == 1:
        partes = [str(anotacao.entrada.pergunta), *historico]
    elif incluir_historico_em_multi and bp.tem_historico:
        partes = [str(comp.trecho.texto), *historico]
    else:
        partes = [str(comp.trecho.texto)]
    raw = " ".join(partes)
    return raw, _normalizar_frase(raw)


def _nomes_local_obrigatorios(slots: dict[str, Any]) -> tuple[list[list[str]], str | None]:
    local = str(slots.get("local", "")).strip()
    gran = slots.get("granularidade_local")
    uf_raw = str(slots.get("uf_local", "")).strip().upper()

    def _sem_uf(nome: str) -> str:
        return re.sub(r"/[A-Za-z]{2}$", "", nome.strip())

    m = re.match(r"(?i)^bairro\s+(.+?),\s*(?:em\s+)?(.+)$", local)
    if m and gran in (None, "bairro_municipio"):
        return [[_normalizar_frase(m.group(1))], [_normalizar_frase(_sem_uf(m.group(2)))]], None
    if re.match(r"(?i)^bairro\s+", local):
        return [[_normalizar_frase(re.sub(r"(?i)^bairro\s+", "", local))]], None
    if gran == "estado":
        m_uf_suf = re.search(r"/([A-Za-z]{2})$", local)
        uf_efetiva = (
            uf_raw
            if len(uf_raw) == 2 and uf_raw.isalpha()
            else (m_uf_suf.group(1).upper() if m_uf_suf else None)
        )
        return [[_normalizar_frase(_sem_uf(local))]], uf_efetiva
    return [[_normalizar_frase(_sem_uf(local))]], None


def _uf_presente_raw(uf_upper: str, raw: str) -> bool:
    pos_guard = r"(?!\s*[-/]?\s*0*\d{1,2}\b)" if uf_upper == "SE" else ""
    padrao_ctx = (
        rf"(?:(?<![A-Za-zÀ-ÿ])(?i:em|no|na|nos|nas|de|do|da|para|pra)\s+|/|\(|,\s*"
        rf"|\b(?i:estado)\s+(?:(?i:de|do|da)\s+)?|\b(?i:uf)\s+)"
        rf"{re.escape(uf_upper)}(?![A-Za-zÀ-ÿ0-9]){pos_guard}"
    )
    padrao_isolado = rf"(?<![A-Za-zÀ-ÿ0-9\-]){re.escape(uf_upper)}(?![A-Za-zÀ-ÿ0-9]){pos_guard}"
    return bool(re.search(padrao_ctx, raw) or re.search(padrao_isolado, raw))


def _checar_local_presente(slots: dict[str, Any], raw: str, norm: str) -> bool:
    grupos, uf_sigla = _nomes_local_obrigatorios(slots)
    for idx_g, grupo in enumerate(grupos):
        if any(_contem_frase(norm, alt) for alt in grupo if alt):
            continue
        if idx_g == 0 and uf_sigla is not None and _uf_presente_raw(uf_sigla, raw):
            continue
        return False
    return True


def _checar_pistas_em_norm(mapa: dict[str, tuple[str, ...]], valor: str, norm: str) -> bool:
    pistas = mapa.get(_sem_acentos_lower(valor))
    return pistas is None or any(re.search(p, norm) for p in pistas)


def _checar_metarotulos_e_jargao(anotacao: Any) -> str | None:
    textos = [str(anotacao.entrada.pergunta), *(str(h) for h in anotacao.entrada.historico)]
    for txt in textos:
        if _RE_METAROTULO_OU_JARGAO_PROIBIDO.search(_normalizar_frase(txt)):
            return "METAROTULO_OU_JARGAO_PROIBIDO"
    return None


def _checar_substituicao_agravo_span(span_txt: str, ag_esp: str) -> str | None:
    perfil_esp = AGRAVOS_POR_NOME.get(ag_esp)
    if perfil_esp is None or _texto_menciona_agravo(span_txt, perfil_esp.aliases_busca, ag_esp):
        return None
    for p in PERFIS_AGRAVOS:
        if p.nome == ag_esp:
            continue
        if p.nome == "SRAG" and ag_esp in _AGRAVOS_RESPIRATORIOS_GRUPO:
            continue
        if _texto_menciona_agravo(span_txt, p.aliases_busca, p.nome):
            return "AGRAVO_DIVERGENTE_BLUEPRINT"
    return None


def _valor_slot_canonico(chave: str, slots: dict[str, Any]) -> str | None:
    if chave == "periodo":
        p_can = slots.get("periodo_canonico")
        if isinstance(p_can, dict) and p_can.get("inicio") and p_can.get("fim"):
            return f"{p_can['inicio']}..{p_can['fim']}"
        val = slots.get("periodo")
        return _normalizar_frase(str(val)) if isinstance(val, str) and val.strip() else None
    val = slots.get(chave)
    return _normalizar_frase(str(val)) if isinstance(val, str) and val.strip() else None


def _slots_herdados_componente(bp: BlueprintExemploV7, comp: Any) -> set[str]:
    mapa_bp = {c.id: c for c in bp.componentes}
    slots_filho = mapa_bp[comp.id].slots if getattr(comp, "id", None) in mapa_bp else getattr(comp, "slots", {})
    anc_vals: dict[str, set[str]] = {"agravo": set(), "local": set(), "periodo": set(), "subgrupo": set()}
    visitados: set[str] = set()
    fila = list(getattr(comp, "depende_de", ()) or ())
    while fila:
        dep_id = fila.pop(0)
        if dep_id in visitados:
            continue
        visitados.add(dep_id)
        anc = mapa_bp.get(dep_id)
        if anc is None:
            continue
        aslots = anc.slots
        for k in anc_vals:
            v_anc = _valor_slot_canonico(k, aslots)
            if v_anc is not None:
                anc_vals[k].add(v_anc)
        for p_dep in getattr(anc, "depende_de", ()) or ():
            if p_dep not in visitados:
                fila.append(p_dep)

    slots_herdados: set[str] = set()
    for k, valores_anc in anc_vals.items():
        if not valores_anc:
            continue
        v_filho = _valor_slot_canonico(k, slots_filho)
        if v_filho is None or v_filho in valores_anc:
            slots_herdados.add(k)
    return slots_herdados


def _mes_presente_no_texto(mes: int, raw: str, norm: str) -> bool:
    nome, abrev = _MESES_NOMES_NORM[mes - 1]
    if re.search(rf"\b(?:{nome}|{abrev})\b", norm):
        return True
    return bool(
        re.search(rf"(?:^|[\s(])0?{mes}[/-]20\d{{2}}\b", raw)
        or re.search(rf"(?<![/-])\b(?:0?[1-9]|[12]\d|3[01])[/-]0?{mes}(?:[/-]\d{{2,4}}|\b)(?![/-]\d)", raw),
    )


def _checar_se_faixa_slot(p_txt_norm: str, norm: str) -> bool:
    semanas_esp = {int(g) for m in _RE_SE_NUMEROS.finditer(p_txt_norm) for g in m.groups() if g is not None}
    if not semanas_esp:
        return False
    semanas_obs = {int(g) for m in _RE_SE_NUMEROS.finditer(norm) for g in m.groups() if g is not None}
    return semanas_esp.issubset(semanas_obs)


def _checar_trim_sem_slot(p_txt_norm: str, norm: str) -> bool:
    eh_sem = "semestre" in p_txt_norm
    if eh_sem:
        if not re.search(r"\bsemestres?\b", norm):
            return False
    elif not re.search(r"\b(?:trimestres?|tri|q[1-4])\b", norm):
        return False
    m_ord = re.search(r"\b(1o?|2o?|3o?|4o?|primeiro|segundo|terceiro|quarto|q[1-4])\b", p_txt_norm)
    if not m_ord:
        return False
    ord_n = _MAPA_ORDINAIS_NORMA.get(m_ord.group(1))
    if ord_n is None or (eh_sem and ord_n > 2):
        return False
    uni_re = r"semestres?" if eh_sem else r"(?:trimestres?|tri)"
    toks_ord = "|".join(re.escape(t) for t in _ORDINAIS_TEXTO[ord_n] if not t.startswith("q"))
    padrao_ord = (
        rf"\b(?:{toks_ord})\s+{uni_re}\b"
        rf"|\b(?:{toks_ord})\s*(?:a|e|ate)\s*(?:[1-4]o?|primeiro|segundo|terceiro|quarto)\s+{uni_re}\b"
        rf"|\b(?:[1-4]o?|primeiro|segundo|terceiro|quarto)\s*(?:a|e|ate)\s*(?:{toks_ord})\s+{uni_re}\b"
    )
    if not eh_sem:
        padrao_ord += rf"|\bq{ord_n}\b"
    return bool(re.search(padrao_ord, norm))


def _dia_mes_presente(dia: int, mes: int, raw: str, norm: str) -> bool:
    nome, abrev = _MESES_NOMES_NORM[mes - 1]
    if re.search(rf"(?<![/-])\b0*{dia}[/-]0*{mes}(?:[/-]\d{{2,4}}|\b)(?![/-]\d)", raw):
        return True
    return bool(re.search(rf"\b0*{dia}\s+(?:de\s+)?(?:{nome}|{abrev})\b", norm))


def _periodo_compativel_com_slot(p_can: dict[str, Any], raw: str, norm: str) -> bool:
    fmt = str(p_can.get("formato", ""))
    if fmt == "relativo":
        return bool(_RE_PERIODO_RELATIVO_CLAR.search(norm) or re.search(r"\b(?:mes anterior|ano anterior|ultim[oa]s?|passad[oa])\b", norm))
    try:
        ini = date.fromisoformat(str(p_can["inicio"]))
        fim = date.fromisoformat(str(p_can["fim"]))
    except (KeyError, TypeError, ValueError):
        return True
    anos_aceitos = {str(ini.year), str(fim.year)}
    if not any(re.search(rf"\b{a}\b", norm) for a in anos_aceitos):
        return False
    p_txt_norm = _normalizar_frase(str(p_can.get("texto", "")))
    if fmt == "se_faixa":
        return _checar_se_faixa_slot(p_txt_norm, norm)
    if fmt == "trimestre_semestre":
        return _checar_trim_sem_slot(p_txt_norm, norm)
    if fmt == "mes_isolado":
        return _mes_presente_no_texto(ini.month, raw, norm)
    if fmt == "faixa_meses":
        return _mes_presente_no_texto(ini.month, raw, norm) and _mes_presente_no_texto(fim.month, raw, norm)
    if fmt == "dd_mm":
        if ini.month == fim.month:
            nome, abrev = _MESES_NOMES_NORM[ini.month - 1]
            faixa_txt = rf"\b0*{ini.day}\s+(?:a|e|ate)\s+0*{fim.day}(?:\s+(?:de\s+)?(?:{nome}|{abrev})|[/-]0*{ini.month})\b"
            if re.search(faixa_txt, norm) or re.search(
                rf"\b0*{ini.day}[ºo°]?\s*(?:a|e|ate|-|–)\s*0*{fim.day}[/-]0*{ini.month}\b",
                raw,
            ):
                return True
        return _dia_mes_presente(ini.day, ini.month, raw, norm) and _dia_mes_presente(fim.day, fim.month, raw, norm)
    return True


def _slot_ja_introduzido_catafora_reversa(
    bp: BlueprintExemploV7,
    comp: Any,
    chave: str,
    slots: dict[str, Any],
    anotacao: Any,
) -> bool:
    if bp is None or anotacao is None or not getattr(bp, "eh_ordem_reversa", False):
        return False
    val_comp = _valor_slot_canonico(chave, slots)
    if val_comp is None:
        return False
    mapa_bp = {c.id: c for c in bp.componentes}
    comp_bp = mapa_bp.get(comp.id)
    if comp_bp is None:
        return False
    mapa_anot = {c.id: c for c in getattr(anotacao, "componentes", ()) or ()}
    for c_dep_bp in bp.componentes:
        if comp.id not in c_dep_bp.depende_de or c_dep_bp.ordem_discurso >= comp_bp.ordem_discurso:
            continue
        if _valor_slot_canonico(chave, c_dep_bp.slots) != val_comp:
            continue
        c_dep_anot = mapa_anot.get(c_dep_bp.id)
        if c_dep_anot is None:
            continue
        txt_dep = str(c_dep_anot.trecho.texto)
        norm_dep = _normalizar_frase(txt_dep)
        if chave == "agravo":
            ag_esp = str(slots.get("agravo", ""))
            perfil_esp = AGRAVOS_POR_NOME.get(ag_esp)
            if perfil_esp is not None and _texto_menciona_agravo(txt_dep, perfil_esp.aliases_busca, ag_esp):
                return True
        elif chave == "local" and _checar_local_presente(c_dep_bp.slots, txt_dep, norm_dep):
            return True
        elif chave == "periodo" and _tem_mencao_temporal(txt_dep, norm_dep):
            p_can_dep = c_dep_bp.slots.get("periodo_canonico")
            if not isinstance(p_can_dep, dict) or _periodo_compativel_com_slot(p_can_dep, txt_dep, norm_dep):
                return True
        elif chave == "subgrupo" and _checar_pistas_em_norm(_PISTAS_SUBGRUPO, str(slots.get("subgrupo", "")), norm_dep):
            return True
    return False


def _agravo_ja_introduzido_catafora_reversa(
    bp: BlueprintExemploV7,
    comp: Any,
    ag_esp: str,
    anotacao: Any,
) -> bool:
    return _slot_ja_introduzido_catafora_reversa(bp, comp, "agravo", {"agravo": ag_esp}, anotacao)


def _checar_executar(
    bp: BlueprintExemploV7,
    comp: Any,
    slots: dict[str, Any],
    config: ConfigValidacaoRealizacao,
    anotacao: Any,
) -> str | None:
    obrig = set(config.slots_presenca_obrigatoria)
    slots_herdados = _slots_herdados_componente(bp, comp)
    slots_candidatos = {"metrica"} | ({"agravo", "periodo", "local", "subgrupo"} - slots_herdados)
    verificar = slots_candidatos & obrig
    raw, norm = _escopo_componente(bp, comp, anotacao)

    if "agravo" in verificar:
        ag = str(slots.get("agravo", ""))
        perfil = AGRAVOS_POR_NOME.get(ag)
        if (
            perfil is not None
            and not _texto_menciona_agravo(raw, perfil.aliases_busca, ag)
            and not _slot_ja_introduzido_catafora_reversa(bp, comp, "agravo", slots, anotacao)
        ):
            return "SLOT_OBRIGATORIO_AUSENTE_TEXTO"
    if "metrica" in verificar and slots.get("metrica") and not _checar_pistas_em_norm(_PISTAS_METRICA, str(slots["metrica"]), norm):
        return "SLOT_METRICA_AUSENTE_TEXTO"
    if (
        "periodo" in verificar
        and (slots.get("periodo") or slots.get("periodo_canonico"))
        and not _tem_mencao_temporal(raw, norm)
        and not _slot_ja_introduzido_catafora_reversa(bp, comp, "periodo", slots, anotacao)
    ):
        return "SLOT_PERIODO_AUSENTE_TEXTO"
    if (
        config.checar_fidelidade_periodo
        and "periodo" not in slots_herdados
        and isinstance(slots.get("periodo_canonico"), dict)
        and not _periodo_compativel_com_slot(slots["periodo_canonico"], raw, norm)
        and not _slot_ja_introduzido_catafora_reversa(bp, comp, "periodo", slots, anotacao)
    ):
        return "SLOT_PERIODO_DIVERGENTE_BLUEPRINT"
    if (
        "local" in verificar
        and slots.get("local")
        and not _checar_local_presente(slots, raw, norm)
        and not _slot_ja_introduzido_catafora_reversa(bp, comp, "local", slots, anotacao)
    ):
        return "SLOT_LOCAL_AUSENTE_TEXTO"
    if (
        "subgrupo" in verificar
        and slots.get("subgrupo")
        and not _checar_pistas_em_norm(_PISTAS_SUBGRUPO, str(slots["subgrupo"]), norm)
        and not _slot_ja_introduzido_catafora_reversa(bp, comp, "subgrupo", slots, anotacao)
    ):
        return "SLOT_SUBGRUPO_AUSENTE_TEXTO"
    return None


def _checar_clarificar_ausencia(
    bp: BlueprintExemploV7,
    comp: Any,
    slots: dict[str, Any],
    config: ConfigValidacaoRealizacao,
    anotacao: Any,
) -> str | None:
    slot_aus = str(slots.get("slot_ausente_ou_ambiguo", ""))
    if slot_aus not in config.slots_ausencia_clarificar:
        return None
    raw, norm = _escopo_componente(bp, comp, anotacao, incluir_historico_em_multi=True)
    checagens = {
        "periodo": lambda: _periodo_explicito(raw, norm),
        "agravo": lambda: _texto_menciona_algum_agravo(raw),
        "local": lambda: bool(
            _RE_ESTADO_NOME.search(norm)
            or _RE_UF_SIGLA_CONTEXTO.search(raw)
            or _RE_PARA_ESTADO.search(raw)
            or detectar_qualquer_local_texto(raw) is not None
        ),
        "metrica": lambda: bool(_RE_METRICA_FORTE.search(norm)),
        "subgrupo": lambda: bool(_RE_SUBGRUPO_FORTE.search(norm)),
    }
    fn = checagens.get(slot_aus)
    return "SLOT_AUSENTE_PREENCHIDO_CLARIFICAR" if (fn is not None and fn()) else None


def _checar_fidelidade_agravo_componente(
    bp: BlueprintExemploV7,
    comp: Any,
    slots: dict[str, Any],
    herdados: set[str],
    anotacao: Any,
) -> str | None:
    if comp.decisao == "documental" or not slots.get("agravo"):
        return None
    if comp.decisao == "clarificar" and slots.get("slot_ausente_ou_ambiguo") == "agravo":
        return None
    ag_esp = str(slots["agravo"])
    err_sub = _checar_substituicao_agravo_span(str(comp.trecho.texto), ag_esp)
    if err_sub is not None:
        return err_sub
    dec_norm = "nao_respondível" if comp.decisao == "nao_respondivel" else comp.decisao
    if dec_norm in {"clarificar", "nao_respondível", "fora_escopo"} and "agravo" not in herdados:
        perfil_esp = AGRAVOS_POR_NOME.get(ag_esp)
        raw, _ = _escopo_componente(bp, comp, anotacao)
        if (
            perfil_esp is not None
            and not _texto_menciona_agravo(raw, perfil_esp.aliases_busca, ag_esp)
            and not _slot_ja_introduzido_catafora_reversa(bp, comp, "agravo", slots, anotacao)
        ):
            return "SLOT_OBRIGATORIO_AUSENTE_TEXTO"
    return None


def _checar_slots_pos_llm(
    bp: BlueprintExemploV7,
    anotacao: Any,
    config: ConfigValidacaoRealizacao = CONFIG_VALIDACAO_PADRAO,
) -> str | None:
    slots_por_id = {c.id: c.slots for c in bp.componentes}
    for comp in anotacao.componentes:
        slots = slots_por_id.get(comp.id, {})
        herdados = _slots_herdados_componente(bp, comp)
        if config.checar_fidelidade_agravo_nao_executar:
            err_ag = _checar_fidelidade_agravo_componente(bp, comp, slots, herdados, anotacao)
            if err_ag is not None:
                return err_ag
        if comp.decisao == "executar" and config.checar_presenca_slots_executar:
            erro = _checar_executar(bp, comp, slots, config, anotacao)
            if erro is not None:
                return erro
        elif comp.decisao == "clarificar":
            tipo_amb = slots.get("tipo_ambiguidade")
            mot_amb = slots.get("motivo_ambiguo")
            checar_aus = tipo_amb == "ausencia_slot" or mot_amb in {
                "referente_local_sem_ancora",
                "referente_agravo_sem_ancora",
                "referente_periodo_sem_ancora",
            }
            if config.checar_ausencia_slots_clarificar and checar_aus:
                erro = _checar_clarificar_ausencia(bp, comp, slots, config, anotacao)
                if erro is not None:
                    return erro
            if (
                config.checar_fidelidade_periodo
                and slots.get("slot_ausente_ou_ambiguo") != "periodo"
                and "periodo" not in herdados
                and isinstance(slots.get("periodo_canonico"), dict)
            ):
                raw_c, norm_c = _escopo_componente(bp, comp, anotacao)
                if not _periodo_compativel_com_slot(slots["periodo_canonico"], raw_c, norm_c):
                    return "SLOT_PERIODO_DIVERGENTE_BLUEPRINT"
    return None


def _checar_pos_alinhamento(bp: BlueprintExemploV7, anotacao: Any, config: ConfigValidacaoRealizacao) -> str | None:
    if config.checar_ordem_discurso:
        erro = _checar_ordem_discurso(bp, anotacao)
        if erro is not None:
            return erro
    if config.checar_metarotulos_e_jargao:
        erro_meta = _checar_metarotulos_e_jargao(anotacao)
        if erro_meta is not None:
            return erro_meta
    erro_modo = _checar_modo_relacao_estrutural(bp, anotacao, config)
    if erro_modo is not None:
        return erro_modo
    return _checar_slots_pos_llm(bp, anotacao, config)


# --------------------------------------------------------------------------------------
# Telemetria
# --------------------------------------------------------------------------------------


def _montar_telemetria_estilo(
    totais: Counter[str],
    rejeicoes: Counter[str],
    motivos: dict[str, Counter[str]],
    *,
    orfaos: Counter[str],
    ausentes: list[str],
    duplicados: list[str],
    desconhecidos: list[str],
    n_min_alerta: int = 30,
) -> dict[str, Any]:
    estilos_ativos = [est for est in ESTILOS_SUPERFICIE if totais.get(est, 0) > 0]
    rej_q = {est: max(0, rejeicoes.get(est, 0) - orfaos.get(est, 0)) for est in estilos_ativos}
    taxas_brutas = {est: rej_q[est] / totais[est] for est in estilos_ativos}
    taxas_suaves = {est: (rej_q[est] + 0.5) / (totais[est] + 1.0) for est in estilos_ativos}
    razao = (max(taxas_suaves.values()) / min(taxas_suaves.values())) if len(taxas_suaves) >= 2 else 1.0
    n_min_obs = min((totais[est] for est in estilos_ativos), default=0)
    return {
        "totais": {est: totais[est] for est in estilos_ativos},
        "rejeicoes": {est: rejeicoes.get(est, 0) for est in estilos_ativos},
        "rejeicoes_qualidade": rej_q,
        "orfaos_par": {est: orfaos.get(est, 0) for est in estilos_ativos},
        "taxas_rejeicao": taxas_brutas,
        "taxas_suavizadas": taxas_suaves,
        "razao_max_min_estilo": razao,
        "n_min_observado_por_estilo": n_min_obs,
        "alerta_vies_sobrevivencia": bool(n_min_obs >= n_min_alerta and razao > 3.0),
        "ausentes": ausentes,
        "duplicados": duplicados,
        "desconhecidos": desconhecidos,
        "motivos_por_estilo": {k: dict(v) for k, v in motivos.items()},
    }


def acumular_telemetria_estilo(
    telemetrias: list[dict[str, Any]],
    *,
    n_min_alerta: int = 30,
) -> dict[str, Any]:
    """Consolida telemetria entre lotes distintos."""
    totais: Counter[str] = Counter()
    rejeicoes: Counter[str] = Counter()
    orfaos: Counter[str] = Counter()
    motivos: dict[str, Counter[str]] = defaultdict(Counter)
    ausentes: list[str] = []
    duplicados: list[str] = []
    desconhecidos: list[str] = []
    for tel in telemetrias:
        totais.update(tel.get("totais", {}))
        rejeicoes.update(tel.get("rejeicoes", {}))
        orfaos.update(tel.get("orfaos_par", {}))
        for est, cnt in tel.get("motivos_por_estilo", {}).items():
            motivos[est].update(cnt)
        ausentes.extend(tel.get("ausentes", []))
        duplicados.extend(tel.get("duplicados", []))
        desconhecidos.extend(tel.get("desconhecidos", []))
    return _montar_telemetria_estilo(
        totais,
        rejeicoes,
        motivos,
        orfaos=orfaos,
        ausentes=ausentes,
        duplicados=duplicados,
        desconhecidos=desconhecidos,
        n_min_alerta=n_min_alerta,
    )


# --------------------------------------------------------------------------------------
# Processamento de respostas
# --------------------------------------------------------------------------------------


def _processar_item_unico(
    resp: Any,
    bp: BlueprintExemploV7,
    *,
    config: ConfigValidacaoRealizacao = CONFIG_VALIDACAO_PADRAO,
    model_id: str | None = None,
    prompt_hash: str | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    erro_pre, hist_norm, ev_cit = _validar_estrutura_resposta_llm(resp, bp)
    if erro_pre is not None:
        return None, erro_pre
    specs = [
        SpecComponenteBlueprint(id=c.id, decisao=c.decisao, depende_de=tuple(c.depende_de))
        for c in bp.componentes
    ]
    perg_nfc = unicodedata.normalize("NFC", str(resp["pergunta_marcada"]))
    res: ResultadoAlinhamentoV7 = alinhar_marcadores_inline(
        item_id=f"v7_{bp.blueprint_id}",
        familia_id=bp.familia_id,
        pergunta_marcada=perg_nfc,
        especificacoes=specs,
        historico_marcado=hist_norm,
        esclarecimento=resp.get("esclarecimento"),
        exigir_nfc_entrada=False,
    )
    if not res.aprovado or res.anotacao is None:
        return None, (res.motivo_rejeicao.value if res.motivo_rejeicao is not None else "ALINHAMENTO_FALHOU")
    erro_pos = _checar_pos_alinhamento(bp, res.anotacao, config)
    if erro_pos is not None:
        return None, erro_pos
    registro: dict[str, Any] = {
        "blueprint_id": bp.blueprint_id,
        "spec_hash": bp.spec_hash(),
        "prompt_hash": prompt_hash or calcular_prompt_hash_instrucoes(),
        "model_id": model_id or DEFAULT_MODEL_ID,
        "papel": bp.papel,
        "estilo": bp.estilo,
        "canal": bp.canal,
        "modo_relacao": bp.modo_relacao,
        "raiz_id": bp.raiz_id,
        "template_id": bp.template_id,
        "cenario_canonico_id": bp.cenario_canonico_id,
        "origem_dado": bp.origem_dado,
        "par_minimo_id": bp.par_minimo_id,
        "pergunta_marcada": perg_nfc,
        "historico": hist_norm,
        "evidencias_citadas": ev_cit,
        "anotacao": res.anotacao.model_dump(mode="json"),
    }
    if resp.get("esclarecimento") is not None:
        registro["esclarecimento"] = resp["esclarecimento"]
    return registro, None


def _avaliar_primeira_valida(
    candidatas: list[Any],
    bp: BlueprintExemploV7,
    *,
    config: ConfigValidacaoRealizacao,
    model_id: str | None,
    prompt_hash: str | None,
) -> tuple[dict[str, Any] | None, str | None]:
    primeiro_motivo: str | None = None
    for resp in candidatas:
        reg, motivo = _processar_item_unico(resp, bp, config=config, model_id=model_id, prompt_hash=prompt_hash)
        if reg is not None:
            return reg, None
        primeiro_motivo = primeiro_motivo or motivo or "ERRO"
    return None, primeiro_motivo or "ERRO"


def _filtrar_pares_completos_lote(
    aprovados_parciais: list[dict[str, Any]],
    escopo: dict[str, BlueprintExemploV7],
    rejeicoes: Counter[str],
    orfaos: Counter[str],
    motivos: dict[str, Counter[str]],
    *,
    ja_aprovados_pares: Collection[str] | None = None,
) -> list[dict[str, Any]]:
    esperados = Counter(bp.par_minimo_id for bp in escopo.values() if bp.par_minimo_id is not None)
    contagem_pares = Counter(r["par_minimo_id"] for r in aprovados_parciais if r["par_minimo_id"] is not None)
    ja_ok = set(ja_aprovados_pares) if ja_aprovados_pares is not None else set()
    aprovados: list[dict[str, Any]] = []
    for r in aprovados_parciais:
        pid = r["par_minimo_id"]
        if pid is not None and pid not in ja_ok and contagem_pares[pid] < max(2, esperados[pid]):
            rejeicoes[r["estilo"]] += 1
            orfaos[r["estilo"]] += 1
            motivos[r["estilo"]]["PAR_MINIMO_INCOMPLETO"] += 1
            continue
        aprovados.append(r)
    return aprovados


def processar_respostas_lote(
    respostas: list[dict[str, Any]],
    *,
    mapa_blueprints: dict[str, BlueprintExemploV7],
    config: ConfigValidacaoRealizacao = CONFIG_VALIDACAO_PADRAO,
    model_id: str | None = None,
    prompt_hash: str | None = None,
    ids_esperados: Collection[str] | None = None,
    ja_aprovados_pares: Collection[str] | None = None,
) -> dict[str, Any]:
    """Valida respostas inline, descarta pares mínimos incompletos e consolida telemetria."""
    ids_set = set(ids_esperados) if ids_esperados is not None else None
    escopo = {bid: bp for bid, bp in mapa_blueprints.items() if ids_set is None or bid in ids_set}
    totais: Counter[str] = Counter(bp.estilo for bp in escopo.values())
    rejeicoes: Counter[str] = Counter()
    orfaos: Counter[str] = Counter()
    motivos: dict[str, Counter[str]] = defaultdict(Counter)
    desconhecidos: list[str] = []

    respostas_por_id: dict[str, list[Any]] = defaultdict(list)
    for resp in respostas:
        bid = str(resp.get("blueprint_id", "")) if isinstance(resp, dict) else ""
        if bid not in escopo:
            desconhecidos.append(bid)
            continue
        respostas_por_id[bid].append(resp)
    duplicados = sorted(b for b, rs in respostas_por_id.items() if len(rs) > 1)

    aprovados_parciais: list[dict[str, Any]] = []
    ausentes: list[str] = []
    for bid, bp in escopo.items():
        candidatas = respostas_por_id.get(bid)
        if not candidatas:
            ausentes.append(bid)
            rejeicoes[bp.estilo] += 1
            motivos[bp.estilo]["RESPOSTA_AUSENTE"] += 1
            continue
        reg, motivo = _avaliar_primeira_valida(
            candidatas, bp, config=config, model_id=model_id, prompt_hash=prompt_hash,
        )
        if reg is None:
            rejeicoes[bp.estilo] += 1
            motivos[bp.estilo][motivo or "ERRO"] += 1
        else:
            aprovados_parciais.append(reg)

    aprovados = _filtrar_pares_completos_lote(
        aprovados_parciais,
        escopo,
        rejeicoes,
        orfaos,
        motivos,
        ja_aprovados_pares=ja_aprovados_pares,
    )
    aberturas = extrair_aberturas_proibidas([a["anotacao"]["entrada"]["pergunta"] for a in aprovados])
    telemetria = _montar_telemetria_estilo(
        totais,
        rejeicoes,
        motivos,
        orfaos=orfaos,
        ausentes=sorted(ausentes),
        duplicados=duplicados,
        desconhecidos=desconhecidos,
    )
    return {
        "aprovados": aprovados,
        "telemetria_estilo": telemetria,
        "aberturas_proibidas_sugeridas": aberturas,
    }


# --------------------------------------------------------------------------------------
# Cache JSONL (concorrência-seguro e multi-modelo)
# --------------------------------------------------------------------------------------

_CacheChave = tuple[str, str, str]
_ERRNOS_LOCK_CONTENCAO: frozenset[int] = frozenset(
    e for e in (errno.EACCES, errno.EAGAIN, getattr(errno, "EWOULDBLOCK", errno.EAGAIN), getattr(errno, "EDEADLK", errno.EAGAIN))
)


@dataclass(frozen=True)
class ResultadoSalvamento:
    gravados: int
    ignorados: tuple[str, ...]
    linhas_corrompidas: int
    total_no_arquivo: int


def _chave_cache_registro(obj: dict[str, Any]) -> _CacheChave:
    return (str(obj.get("blueprint_id", "")), str(obj.get("model_id", "")), str(obj.get("prompt_hash", "")))


def _tentar_travar_fd(fd: int) -> None:
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    elif msvcrt is not None:  # pragma: no cover
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)


def _destravar_fd(fd: int) -> None:
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_UN)
    elif msvcrt is not None:  # pragma: no cover
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


@contextmanager
def _lock_exclusivo(caminho_lock: Path, timeout_s: float) -> Iterator[None]:
    """Lock exclusivo entre processos e threads via arquivo sidecar."""
    caminho_lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(caminho_lock), os.O_RDWR | os.O_CREAT, 0o644)
    travado = False
    try:
        if fcntl is None and msvcrt is None:  # pragma: no cover
            warnings.warn("sem suporte a lock de arquivo nesta plataforma; escrita concorrente não é segura", stacklevel=3)
        else:
            inicio = time.monotonic()
            while True:
                try:
                    _tentar_travar_fd(fd)
                    travado = True
                    break
                except OSError as exc:
                    if exc.errno not in _ERRNOS_LOCK_CONTENCAO:
                        raise
                    if time.monotonic() - inicio > timeout_s:
                        raise TimeoutError(f"timeout ao obter lock {caminho_lock}") from exc
                    time.sleep(0.05)
        yield
    finally:
        try:
            if travado:
                _destravar_fd(fd)
        finally:
            os.close(fd)


def _ler_jsonl_tolerante(caminho: Path) -> tuple[dict[_CacheChave, dict[str, Any]], int]:
    """Lê JSONL ignorando linhas corrompidas; deduplica por ``(blueprint_id, model_id, prompt_hash)``."""
    registros: dict[_CacheChave, dict[str, Any]] = {}
    corrompidas = 0
    if not caminho.is_file():
        return registros, corrompidas
    with caminho.open("r", encoding="utf-8", errors="replace") as fh:
        for linha in fh:
            if not linha.strip():
                continue
            try:
                obj = json.loads(linha)
            except json.JSONDecodeError:
                corrompidas += 1
                continue
            if not isinstance(obj, dict) or not obj.get("blueprint_id"):
                corrompidas += 1
                continue
            registros[_chave_cache_registro(obj)] = obj
    return registros, corrompidas


def _gravar_jsonl_atomico(caminho: Path, registros: dict[_CacheChave, dict[str, Any]]) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=str(caminho.parent), prefix=f"{caminho.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for chave in sorted(registros):
                fh.write(json.dumps(registros[chave], ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, caminho)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _preparar_registros_salvamento(
    registros: list[dict[str, Any]],
    *,
    model_id: str | None,
    prompt_hash: str | None,
) -> tuple[dict[_CacheChave, dict[str, Any]], list[str]]:
    p_hash = prompt_hash or calcular_prompt_hash_instrucoes()
    m_id = model_id or DEFAULT_MODEL_ID
    preparados: dict[_CacheChave, dict[str, Any]] = {}
    ignorados: list[str] = []
    for reg in registros:
        item = dict(reg)
        item["prompt_hash"] = (prompt_hash if prompt_hash is not None else item.get("prompt_hash")) or p_hash
        item["model_id"] = (model_id if model_id is not None else item.get("model_id")) or m_id
        bid = str(item.get("blueprint_id", ""))
        if not bid or not item.get("spec_hash"):
            ignorados.append(bid or "<sem_blueprint_id>")
            continue
        preparados[_chave_cache_registro(item)] = item
    return preparados, ignorados


def salvar_cache_realizacoes_jsonl(
    caminho: Path,
    registros: list[dict[str, Any]] | dict[str, dict[str, Any]],
    *,
    model_id: str | None = None,
    prompt_hash: str | None = None,
    estrito: bool = True,
    timeout_lock_s: float = 120.0,
) -> ResultadoSalvamento:
    """Persiste aprovações (ler→mesclar→gravar) sob lock exclusivo, com temporário único e ``os.replace``."""
    registros = list(registros.values()) if isinstance(registros, dict) else list(registros)
    preparados, ignorados = _preparar_registros_salvamento(
        registros, model_id=model_id, prompt_hash=prompt_hash,
    )
    if ignorados:
        if estrito:
            raise ValueError(f"registros sem blueprint_id/spec_hash: {ignorados[:10]}")
        warnings.warn(f"{len(ignorados)} registro(s) ignorado(s) por falta de blueprint_id/spec_hash", stacklevel=2)

    caminho.parent.mkdir(parents=True, exist_ok=True)
    with _lock_exclusivo(caminho.with_name(f"{caminho.name}.lock"), timeout_lock_s):
        existentes, corrompidas = _ler_jsonl_tolerante(caminho)
        if corrompidas:
            warnings.warn(f"{corrompidas} linha(s) corrompida(s) descartada(s) ao regravar {caminho}", stacklevel=2)
        existentes.update(preparados)
        _gravar_jsonl_atomico(caminho, existentes)
    return ResultadoSalvamento(
        gravados=len(preparados),
        ignorados=tuple(ignorados),
        linhas_corrompidas=corrompidas,
        total_no_arquivo=len(existentes),
    )


def _reconstruir_pergunta_marcada(anot: dict[str, Any]) -> str:
    perg = str(anot.get("entrada", {}).get("pergunta", ""))
    comps_validos: list[dict[str, Any]] = []
    for c in anot.get("componentes", []):
        if not isinstance(c, dict):
            return ""
        tr = c.get("trecho")
        if not isinstance(tr, dict) or tr.get("fonte") != "pergunta":
            continue
        ini = tr.get("inicio")
        fim = tr.get("fim")
        if not (isinstance(ini, int) and not isinstance(ini, bool) and isinstance(fim, int) and not isinstance(fim, bool)):
            return ""
        comps_validos.append(c)
    comps_validos.sort(key=lambda c: int(c["trecho"]["inicio"]), reverse=True)
    pm = perg
    ultimo_inicio = len(perg)
    for c in comps_validos:
        ini = int(c["trecho"]["inicio"])
        fim = int(c["trecho"]["fim"])
        if ini < 0 or fim < ini or fim > ultimo_inicio:
            return ""
        pm = pm[:ini] + f"[[{c['id']}|{c['trecho']['texto']}]]" + pm[fim:]
        ultimo_inicio = ini
    return pm


def _resposta_a_partir_de_registro(obj: dict[str, Any]) -> dict[str, Any]:
    """Reconstitui resposta do LLM preservando ``esclarecimento`` e spans válidos."""
    resp = dict(obj)
    anot = resp.get("anotacao") or {}
    if "pergunta_marcada" not in resp:
        resp["pergunta_marcada"] = _reconstruir_pergunta_marcada(anot)
    if "historico" not in resp:
        resp["historico"] = anot.get("entrada", {}).get("historico", [])
    if "esclarecimento" not in resp and anot.get("esclarecimento") is not None:
        resp["esclarecimento"] = anot["esclarecimento"]
    resp.setdefault("evidencias_citadas", [])
    return resp


def _descartar_pares_incompletos_cache(
    validos: dict[str, dict[str, Any]],
    mapa_blueprints: dict[str, BlueprintExemploV7],
) -> int:
    esperados = Counter(bp.par_minimo_id for bp in mapa_blueprints.values() if bp.par_minimo_id is not None)
    contagem = Counter(r["par_minimo_id"] for r in validos.values() if r["par_minimo_id"] is not None)
    removidos = 0
    for bid in list(validos):
        pid = validos[bid]["par_minimo_id"]
        if pid is not None and contagem[pid] < max(2, esperados[pid]):
            del validos[bid]
            removidos += 1
    return removidos


def _checar_chaves_cache_entrada(
    obj: dict[str, Any],
    bp: BlueprintExemploV7,
    hashes_aceitos: Collection[str],
    m_id: str,
) -> str | None:
    if obj.get("spec_hash") != bp.spec_hash():
        return "spec_divergente"
    if obj.get("prompt_hash") not in hashes_aceitos:
        return "prompt_divergente"
    if obj.get("model_id") != m_id:
        return "modelo_divergente"
    return None


def carregar_cache_realizacoes_com_diagnostico(
    caminho: Path,
    *,
    mapa_blueprints: dict[str, BlueprintExemploV7],
    model_id: str | None = None,
    prompt_hash: str | None = None,
    prompt_hashes_aceitos: Collection[str] | None = None,
    config: ConfigValidacaoRealizacao = CONFIG_VALIDACAO_PADRAO,
    timeout_lock_s: float = 120.0,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Carrega do cache só realizações com chave estendida coincidente, revalidadas em CPU e com pares completos."""
    diag: dict[str, Any] = {
        "linhas_corrompidas": 0,
        "bp_desconhecido": 0,
        "spec_divergente": 0,
        "prompt_divergente": 0,
        "modelo_divergente": 0,
        "revalidacao_falhou": {},
        "par_incompleto": 0,
        "validos": 0,
    }
    if not caminho.is_file():
        return {}, diag
    p_hash = prompt_hash or calcular_prompt_hash_instrucoes()
    hashes_ordenados = list(dict.fromkeys(prompt_hashes_aceitos)) if prompt_hashes_aceitos is not None else [p_hash]
    if not hashes_ordenados:
        hashes_ordenados = [p_hash]
    hashes_set = set(hashes_ordenados)
    prioridade_hash = {h: i for i, h in enumerate(hashes_ordenados)}
    m_id = model_id or DEFAULT_MODEL_ID

    with _lock_exclusivo(caminho.with_name(f"{caminho.name}.lock"), timeout_lock_s):
        registros, diag["linhas_corrompidas"] = _ler_jsonl_tolerante(caminho)

    ordenadas = sorted(
        registros.values(),
        key=lambda o: (prioridade_hash.get(str(o.get("prompt_hash", "")), len(hashes_ordenados)), str(o.get("blueprint_id", ""))),
    )
    falhas: Counter[str] = Counter()
    validos: dict[str, dict[str, Any]] = {}
    for obj in ordenadas:
        bid = str(obj.get("blueprint_id", ""))
        if bid in validos:
            continue
        bp = mapa_blueprints.get(bid)
        if bp is None:
            diag["bp_desconhecido"] += 1
            continue
        erro_chave = _checar_chaves_cache_entrada(obj, bp, hashes_set, m_id)
        if erro_chave is not None:
            diag[erro_chave] += 1
            continue
        reg, motivo = _processar_item_unico(
            _resposta_a_partir_de_registro(obj),
            bp,
            config=config,
            model_id=str(obj["model_id"]),
            prompt_hash=str(obj["prompt_hash"]),
        )
        if reg is None:
            falhas[motivo or "ERRO"] += 1
            continue
        reg["spec_hash"] = obj["spec_hash"]
        validos[bid] = reg
    diag["revalidacao_falhou"] = dict(falhas)
    diag["par_incompleto"] = _descartar_pares_incompletos_cache(validos, mapa_blueprints)
    diag["validos"] = len(validos)
    return validos, diag


def carregar_cache_realizacoes_jsonl(
    caminho: Path,
    *,
    mapa_blueprints: dict[str, BlueprintExemploV7],
    model_id: str | None = None,
    prompt_hash: str | None = None,
    prompt_hashes_aceitos: Collection[str] | None = None,
    config: ConfigValidacaoRealizacao = CONFIG_VALIDACAO_PADRAO,
    timeout_lock_s: float = 120.0,
) -> dict[str, dict[str, Any]]:
    """Versão sem diagnóstico de ``carregar_cache_realizacoes_com_diagnostico``."""
    validos, _diag = carregar_cache_realizacoes_com_diagnostico(
        caminho,
        mapa_blueprints=mapa_blueprints,
        model_id=model_id,
        prompt_hash=prompt_hash,
        prompt_hashes_aceitos=prompt_hashes_aceitos,
        config=config,
        timeout_lock_s=timeout_lock_s,
    )
    return validos
