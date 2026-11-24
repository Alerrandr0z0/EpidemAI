"""Configuração, preparo de lotes e construção de prompts de realização inline."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from typing import Any
import unicodedata

from ..planejador_blueprints import BlueprintExemploV7
from ..recursos import UFS_DISJUNTAS_POR_PAPEL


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
