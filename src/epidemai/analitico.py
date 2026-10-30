"""
AGENTE E COMPILADOR DE DADOS ANALÍTICOS (FATIA 2, FASE 1)
=========================================================
Converte perguntas de linguagem natural sobre a base de SRAG de Mossoró
em contratos tipados `Consulta`, executa deterministicamente contra o snapshot
read-only e formata cartões analíticos com selo epistêmico DADO / DADO_PARCIAL.

Invariantes e Blindagens:
1. Sem Silent Drop: Filtros não compreendidos ou não suportados pelo catálogo
   nunca são ignorados em silêncio; perguntas com critérios residuais não atendidos
   são recusadas com explicação clara, impedindo cálculos sobre coortes erradas.
2. Extração semântica granular:
   - Sexo (M / F)
   - Idade específica, faixas e grupos etários
   - Bairros canônicos e sub-bairros mapeados
   - Gravidade clínica (UTI, hospitalização, ventilação)
   - Agente etiológico (COVID-19, Influenza)
   - Séries temporais e rankings
3. Paridade epidemiológica estrita com o SRAGBack.
"""
from __future__ import annotations

import datetime as dt
import logging
import re
from pathlib import Path
from typing import Any, Iterator

from .cartao import formatar_cartao_analitico
from .config import settings
from .consulta import (
    Consulta,
    DimensaoID,
    Escopo,
    Filtros,
    MetricaID,
    Ordenacao,
    Periodo,
    obter_proveniencia,
)
from .claims_guard import ClaimsGuard, FactPack, construir_fact_pack
from .executor_generico import executar_query_spec_local
from .extrasor_slots import (
    MESES_MAP,
    extrair_slots_fechados,
    normalizar_texto,
)
from .intencao import (
    definicao_de_medida,
    medida_de,
    motivo_denominador_zero,
    spec_de_campos_ativos,
)
from .query_spec import QuerySpec
from .resolvedor import (
    QuerySpecCompat,
    _DimensaoCompat,
    _FiltrosCompat,
    dividir_oracoes,
    resolver_consulta_analitica,
)
from .roteador import RotaIntencao, avaliar_requisicao
from .semantica import ClassificadorSemanticoBiEncoder, obter_classificador_semantico
from .sintetizador import (
    compor_resposta_analitica,
    compor_resposta_analitica as _compor_resposta_analitica,
    gerar_fallback_determinista,
    gerar_fallback_determinista as _gerar_fallback_determinista,
    gerar_sintese_com_guard,
    gerar_sintese_com_guard as _gerar_sintese_com_guard,
    montar_prompt_sintese,
    montar_prompt_sintese as _montar_prompt_sintese,
)

log = logging.getLogger(__name__)

_norm = normalizar_texto
_extrair_slots_fechados = extrair_slots_fechados


def _obter_motivo_msg_fora_de_escopo(decisao: Any) -> str:
    if not decisao.escopo.eh_srag:
        return (
            f"A base local integrada cobre apenas notificações de **SRAG (Síndrome Respiratória Aguda Grave)**. "
            f"Consultas quantitativas sobre **{decisao.escopo.agravo}** não estão disponíveis nesta versão."
        )
    elif not decisao.escopo.eh_mossoro:
        return (
            f"A base analítica local cobre exclusivamente o município de **Mossoró/RN**. "
            f"Consultas sobre **{decisao.escopo.territorio}** serão disponibilizadas na subfatia nacional (2B)."
        )
    return (
        "Esta pergunta está fora do escopo de vigilância epidemiológica e saúde pública do assistente."
    )


def _resolver_sentencas(
    pergunta: str,
    historico: list[dict[str, str]] | None = None,
) -> tuple[list[tuple[str, Any]], list[tuple[str, list[str]]]]:
    from .estado_conversacional import resolver_turno_com_historico

    sentencas_validas: list[tuple[str, Any]] = []
    sentencas_invalidas: list[tuple[str, list[str]]] = []

    candidatos = dividir_oracoes(pergunta)

    # 1. Se a pergunta é composta por 2+ orações, resolve cada oração individualmente
    if len(candidatos) > 1:
        for candidato in candidatos:
            if historico:
                res_h = resolver_turno_com_historico(candidato, historico)
                if res_h.eh_elipse or res_h.eh_continuacao:
                    if res_h.sobras:
                        sentencas_invalidas.append((candidato, res_h.sobras))
                    elif res_h.consulta is not None:
                        sentencas_validas.append((candidato, res_h.consulta))
                    continue

            consulta_c, sobras_c, _ = resolver_consulta_analitica(candidato)
            if sobras_c:
                sentencas_invalidas.append((candidato, sobras_c))
            elif consulta_c is not None:
                sentencas_validas.append((candidato, consulta_c))

        return sentencas_validas, sentencas_invalidas

    # 2. Oracão única: avalia continuidade com histórico primeiro
    if historico:
        res_h = resolver_turno_com_historico(pergunta, historico)
        if res_h.eh_elipse or res_h.eh_continuacao:
            if res_h.sobras:
                sentencas_invalidas.append((pergunta, res_h.sobras))
            elif res_h.consulta is not None:
                sentencas_validas.append((pergunta, res_h.consulta))
            return sentencas_validas, sentencas_invalidas

    # 3. Resolução isolada de oração única
    consulta_c, sobras_c, _ = resolver_consulta_analitica(pergunta)
    if sobras_c:
        sentencas_invalidas.append((pergunta, sobras_c))
    elif consulta_c is not None:
        sentencas_validas.append((pergunta, consulta_c))

    return sentencas_validas, sentencas_invalidas


def _obter_msg_filtros_nao_suportados(
    sentencas_invalidas: list[tuple[str, list[str]]],
) -> tuple[str, list[str]]:
    todos_sobras = []
    for _, sobras_c in sentencas_invalidas:
        for s in sobras_c:
            if s not in todos_sobras:
                todos_sobras.append(s)
    crit_str = ", ".join(f"**'{s}'**" for s in todos_sobras)
    msg_refusa = (
        f"A consulta menciona critérios ou filtros que não estão disponíveis no catálogo analítico atual: {crit_str} "
        f"(como diabéticos, vacinados, comorbidades específicas).\n\n"
        "Para evitar a emissão de cálculos sobre um grupo diferente do solicitado, a consulta não foi executada.\n\n"
        "*Filtros suportados:* Bairros de Mossoró, Sexo (masculino/feminino), Idade específica ou faixa etária, "
        "Ano (2020 a 2026), Gravidade (UTI, hospitalização, ventilação) e Etiologia (COVID-19, Influenza)."
    )
    return msg_refusa, todos_sobras


def _montar_consulta_dict(spec: QuerySpec) -> dict[str, Any]:
    """Monta a estrutura 'consulta' a partir do spec com compatibilidade para fact pack e cartão."""
    filtros_dict: dict[str, Any] = {
        "bairros": [],
        "sexo": None,
        "idade_anos": None,
        "idade_min": None,
        "idade_max": None,
        "faixa_etaria": None,
        "anos_epi": [],
        "classi_fin": [],
        "gravidade": [],
        "periodo": None,
    }

    if hasattr(spec, "_consulta_legada") and spec._consulta_legada is not None:
        f_leg = getattr(spec._consulta_legada, "filtros", None)
        if f_leg is not None:
            dump_leg = f_leg.model_dump(mode="json") if hasattr(f_leg, "model_dump") else dict(f_leg)
            for k, v in dump_leg.items():
                if v is not None and v != []:
                    filtros_dict[k] = v

    condicoes = spec.filtros if isinstance(spec.filtros, list) else []
    for c in condicoes:
        campo = getattr(c, "campo", None) or (c.get("campo") if isinstance(c, dict) else None)
        valor = getattr(c, "valor", None) if not isinstance(c, dict) else c.get("valor")
        if not campo:
            continue
        campo_up = campo.strip().upper()
        if campo_up in ("BAIRRO", "BAIRRO_REF"):
            b_list = valor if isinstance(valor, list) else [valor]
            filtros_dict["bairros"] = list(dict.fromkeys(filtros_dict["bairros"] + [str(b) for b in b_list]))
        elif campo_up in ("SEXO", "CS_SEXO"):
            filtros_dict["sexo"] = str(valor)
        elif campo_up in ("ANO_EPI", "_ANO_EPI", "ANOS_EPI", "ANO_NOTIFICACAO"):
            a_list = valor if isinstance(valor, list) else [valor]
            filtros_dict["anos_epi"] = sorted(list(set(filtros_dict["anos_epi"] + [int(a) for a in a_list])))
        elif campo_up == "CLASSI_FIN":
            cf_list = valor if isinstance(valor, list) else [valor]
            filtros_dict["classi_fin"] = sorted(list(set(filtros_dict["classi_fin"] + [int(cf) for cf in cf_list])))
        elif campo_up == "UTI" and valor == 1:
            if "uti" not in filtros_dict["gravidade"]:
                filtros_dict["gravidade"].append("uti")
        elif campo_up == "HOSPITAL" and valor == 1:
            if "internacao" not in filtros_dict["gravidade"]:
                filtros_dict["gravidade"].append("internacao")
        elif campo_up == "SUPORT_VEN":
            if "ventilacao" not in filtros_dict["gravidade"]:
                filtros_dict["gravidade"].append("ventilacao")

    idade = spec.idade
    if idade is not None:
        op = getattr(idade, "operador", None) or (idade.get("operador") if isinstance(idade, dict) else None)
        val = getattr(idade, "valor", None) if not isinstance(idade, dict) else idade.get("valor")
        val_ate = getattr(idade, "valor_ate", None) if not isinstance(idade, dict) else idade.get("valor_ate")
        if op == "exato":
            filtros_dict["idade_anos"] = val
        elif op == "entre":
            filtros_dict["idade_min"] = val
            filtros_dict["idade_max"] = val_ate
        elif op == "menor" and val == 2:
            filtros_dict["faixa_etaria"] = "menor_2"
        elif op == "maior_igual" and val == 60:
            filtros_dict["faixa_etaria"] = "idoso_60_mais"
        elif op == "maior_igual":
            filtros_dict["idade_min"] = val
        elif op == "maior":
            filtros_dict["idade_min"] = val + 1
        elif op == "menor_igual":
            filtros_dict["idade_max"] = val
        elif op == "menor":
            filtros_dict["idade_max"] = val - 1

    tempo = spec.tempo
    if tempo is not None:
        de = getattr(tempo, "de", None) if not isinstance(tempo, dict) else tempo.get("de")
        ate = getattr(tempo, "ate", None) if not isinstance(tempo, dict) else tempo.get("ate")
        campo_t = getattr(tempo, "campo", None) if not isinstance(tempo, dict) else tempo.get("campo")
        if de or ate:
            filtros_dict["periodo"] = {
                "de": de,
                "ate": ate,
                "base": "sintomas" if campo_t == "DT_SIN_PRI" else "notificacao",
            }

    dimensoes_list = [
        d.campo if hasattr(d, "campo") else (d["campo"] if isinstance(d, dict) else str(d))
        for d in spec.dimensoes
    ]

    consulta_dict = spec.model_dump(mode="json")
    consulta_dict["filtros"] = filtros_dict
    consulta_dict["dimensoes"] = dimensoes_list
    if spec.idade is not None:
        consulta_dict["idade"] = (
            spec.idade.model_dump(mode="json")
            if hasattr(spec.idade, "model_dump")
            else spec.idade
        )
    else:
        consulta_dict["idade"] = None
    if spec.tempo is not None:
        consulta_dict["tempo"] = (
            spec.tempo.model_dump(mode="json")
            if hasattr(spec.tempo, "model_dump")
            else spec.tempo
        )
    else:
        consulta_dict["tempo"] = None

    return consulta_dict


def _executar_spec(
    spec: QuerySpec,
    db_path: Path | str,
    *,
    suprimir_territorial: bool = False,
    hoje: dt.date | None = None,
    agora: dt.datetime | None = None,
) -> dict[str, Any]:
    """Executa consulta analítica via executor genérico e compõe envelope canônico."""
    if hasattr(spec, "_consulta_legada") and not isinstance(spec, QuerySpec):
        spec = spec._consulta_legada
    if isinstance(spec, Consulta):
        from .adaptador_legado import converter_consulta_para_query_spec

        spec = converter_consulta_para_query_spec(spec)
    elif not isinstance(spec, QuerySpec):
        spec = QuerySpec.model_validate(spec)

    res = executar_query_spec_local(
        spec,
        db_path,
        suprimir_territorial=suprimir_territorial,
        hoje=hoje,
        agora=agora,
    )

    defn = definicao_de_medida(spec)
    if res.get("motivo") in ("denominador_zero", "zero_denominador") or (
        res.get("motivo") == "zero_casos" and getattr(spec.medida, "tipo", "") == "razao"
    ):
        res["motivo"] = motivo_denominador_zero(spec)

    den = res.get("denominador")
    if den and isinstance(den, dict) and den.get("valor") == 0:
        res["motivo"] = motivo_denominador_zero(spec)
        res["selo"] = "SEM_RESPOSTA"

    if res.get("metrica"):
        if not res["metrica"].get("rotulo_numerador"):
            res["metrica"]["rotulo_numerador"] = defn.rotulo_numerador
        if not res["metrica"].get("rotulo_denominador"):
            res["metrica"]["rotulo_denominador"] = defn.rotulo_denominador
        if defn.rotulo and res["metrica"].get("rotulo") in ("contagem", "contagem_condicional", "razao"):
            res["metrica"]["rotulo"] = defn.rotulo
        if defn.id and res["metrica"].get("id") in ("contagem", "contagem_condicional", "razao"):
            res["metrica"]["id"] = defn.id
    else:
        res["metrica"] = {
            "id": defn.id,
            "rotulo": defn.rotulo,
            "unidade": spec.medida.unidade or defn.unidade,
            "tipo": defn.tipo,
            "fonte_definicao": defn.fonte_definicao,
            "rotulo_numerador": defn.rotulo_numerador,
            "rotulo_denominador": defn.rotulo_denominador,
        }

    res["consulta"] = _montar_consulta_dict(spec)
    res["contrato_versao"] = "1.0.0"

    return res


def processar_requisicao_analitica(
    pergunta: str,
    db_path: Path | str | None = None,
    historico: list[dict[str, str]] | None = None,
    cliente_llm: Any | None = None,
) -> dict[str, Any]:
    """Processa a requisição completa de dados analíticos na subfatia 2A."""
    db_path = db_path or settings.srag_db
    decisao = avaliar_requisicao(pergunta, historico=historico)

    # 1. Fora de escopo territorial ou agravo diferente
    if decisao.rota == RotaIntencao.FORA_DE_ESCOPO:
        motivo_msg = _obter_motivo_msg_fora_de_escopo(decisao)
        return {
            "selo": "SEM_RESPOSTA",
            "resposta": motivo_msg,
            "fontes": [],
            "guard": {"aprovado": True},
            "rota": "FORA_DE_ESCOPO",
            "motivo": decisao.motivo,
        }

    # 2. Resolução de consulta (com histórico se fornecido)
    sentencas_validas, sentencas_invalidas = _resolver_sentencas(pergunta, historico=historico)

    # Caso 2a: nenhuma sentença válida encontrada
    if not sentencas_validas:
        msg_refusa, todos_sobras = _obter_msg_filtros_nao_suportados(sentencas_invalidas)
        return {
            "selo": "SEM_RESPOSTA",
            "resposta": msg_refusa,
            "fontes": [],
            "guard": {"aprovado": True},
            "rota": "CLARIFICAR",
            "motivo": f"criterios_nao_atendidos: {todos_sobras}",
        }

    # Caso 2b: pelo menos uma sentença válida — responder e avisar sobre as inválidas
    # Executa todas as consultas válidas independentes
    resultados: list[dict[str, Any]] = []
    cartoes: list[str] = []
    packs: list[FactPack] = []
    selos: list[str] = []

    avisos_extras = []
    if sentencas_invalidas:
        termos_nao_sup = []
        for _, sobras_c in sentencas_invalidas:
            termos_nao_sup.extend(sobras_c)
        termos_nao_sup = list(dict.fromkeys(termos_nao_sup))  # dedup mantendo ordem
        avisos_extras.append(
            f"A consulta sobre **{', '.join(termos_nao_sup)}** não está disponível no catálogo analítico v0.1 "
            f"(cobre: Bairros, Sexo, Idade, Ano, Gravidade e Etiologia)."
        )

    for i, (_, consulta) in enumerate(sentencas_validas):
        extras = avisos_extras if i == len(sentencas_validas) - 1 else None
        res = _executar_spec(consulta, db_path)
        resultados.append(res)
        cartoes.append(formatar_cartao_analitico(res, avisos_extras=extras))
        packs.append(construir_fact_pack(res, db_path))
        selos.append(res.get("selo", "DADO"))

    # O selo final é DADO_PARCIAL se houver inválidas ou qualquer DADO_PARCIAL
    selo = "DADO_PARCIAL" if sentencas_invalidas or any(s == "DADO_PARCIAL" for s in selos) else "DADO"

    # Junta os cartões com separador limpo
    texto_cartao = "\n\n---\n\n".join(cartoes)

    prov = obter_proveniencia(db_path)
    fonte_card = {
        "n": 1,
        "citacao": "Base de Notificações SIVEP-Gripe (Mossoró/RN)",
        "pagina": None,
        "trecho": f"Snapshot oficial `{Path(prov.caminho).name}` com {prov.total_registros} registros (SHA-256: {prov.sha256[:12]}...).",
    }

    # Unifica os FactPacks para a síntese global
    all_claims = []
    for p in packs:
        all_claims.extend(p.claims)
    fact_pack = FactPack(
        claims=all_claims,
        periodo_extenso=packs[0].periodo_extenso if packs else "",
        coorte=packs[0].coorte if packs else "",
    )

    # Se for única consulta, passa o resultado normal; se forem múltiplas, síntese multi-pack
    if len(resultados) == 1:
        texto_sintese, guard_verdict = _gerar_sintese_com_guard(
            pergunta, fact_pack, resultados[0], cliente_llm=cliente_llm
        )
    else:
        # Gera a síntese determinística combinada de cada resultado
        partes_sintese = [_gerar_fallback_determinista(packs[i], resultados[i]) for i in range(len(resultados))]
        texto_sintese_candidato = " ".join(p for p in partes_sintese if p)
        guard = ClaimsGuard(fact_pack)
        verdict = guard.verificar(texto_sintese_candidato)
        texto_sintese = texto_sintese_candidato
        guard_verdict = verdict

    resposta_final = _compor_resposta_analitica(texto_cartao, texto_sintese)

    return {
        "selo": selo,
        "resposta": resposta_final,
        "fontes": [fonte_card],
        "guard": guard_verdict.como_dict(),
        "resultado_consulta": resultados[0],
        "fact_pack": fact_pack,
        "rota": "DADOS",
    }


def responder_analitico_stream(
    pergunta: str,
    db_path: Path | str | None = None,
    historico: list[dict[str, str]] | None = None,
    cliente_llm: Any | None = None,
) -> Iterator[dict[str, Any]]:
    """Gera eventos SSE para o fluxo de resposta analítica no chat em duas fases.

    Fase 1: Emite o evento 'inicio' e imediatamente os deltas do cartão determinístico (TTFT ~10ms).
    Fase 2: Gera e valida a síntese explicativa ancorada (ClaimsGuard) e emite seus deltas, finalizando com 'fim'.
    """
    db_path = db_path or settings.srag_db
    decisao = avaliar_requisicao(pergunta, historico=historico)
    tamanho_delta = 40

    # 1. Fora de escopo territorial ou agravo diferente
    if decisao.rota == RotaIntencao.FORA_DE_ESCOPO:
        motivo_msg = _obter_motivo_msg_fora_de_escopo(decisao)
        yield {
            "tipo": "inicio",
            "n_hits": 0,
            "contexto_chars": 0,
            "fontes": [],
        }
        for i in range(0, len(motivo_msg), tamanho_delta):
            yield {"tipo": "delta", "texto": motivo_msg[i : i + tamanho_delta]}
        yield {
            "tipo": "fim",
            "resposta": motivo_msg,
            "selo": "SEM_RESPOSTA",
            "guard": {"aprovado": True},
        }
        return

    # 2. Resolução de consulta
    sentencas_validas, sentencas_invalidas = _resolver_sentencas(pergunta, historico=historico)

    # Caso 2a: nenhuma sentença válida encontrada
    if not sentencas_validas:
        msg_refusa, _ = _obter_msg_filtros_nao_suportados(sentencas_invalidas)
        yield {
            "tipo": "inicio",
            "n_hits": 0,
            "contexto_chars": 0,
            "fontes": [],
        }
        for i in range(0, len(msg_refusa), tamanho_delta):
            yield {"tipo": "delta", "texto": msg_refusa[i : i + tamanho_delta]}
        yield {
            "tipo": "fim",
            "resposta": msg_refusa,
            "selo": "SEM_RESPOSTA",
            "guard": {"aprovado": True},
        }
        return

    # Caso 2b: sentença válida -> Fase 1 (cartão determinístico imediato)
    resultados: list[dict[str, Any]] = []
    cartoes: list[str] = []
    packs: list[FactPack] = []
    selos: list[str] = []

    avisos_extras = []
    if sentencas_invalidas:
        termos_nao_sup = []
        for _, sobras_c in sentencas_invalidas:
            termos_nao_sup.extend(sobras_c)
        termos_nao_sup = list(dict.fromkeys(termos_nao_sup))
        avisos_extras.append(
            f"A consulta sobre **{', '.join(termos_nao_sup)}** não está disponível no catálogo analítico v0.1 "
            f"(cobre: Bairros, Sexo, Idade, Ano, Gravidade e Etiologia)."
        )

    for i, (_, consulta) in enumerate(sentencas_validas):
        extras = avisos_extras if i == len(sentencas_validas) - 1 else None
        res = _executar_spec(consulta, db_path)
        resultados.append(res)
        cartoes.append(formatar_cartao_analitico(res, avisos_extras=extras))
        packs.append(construir_fact_pack(res, db_path))
        selos.append(res.get("selo", "DADO"))

    selo = "DADO_PARCIAL" if sentencas_invalidas or any(s == "DADO_PARCIAL" for s in selos) else "DADO"

    texto_cartao = "\n\n---\n\n".join(cartoes)

    prov = obter_proveniencia(db_path)
    fonte_card = {
        "n": 1,
        "citacao": "Base de Notificações SIVEP-Gripe (Mossoró/RN)",
        "pagina": None,
        "trecho": f"Snapshot oficial `{Path(prov.caminho).name}` com {prov.total_registros} registros (SHA-256: {prov.sha256[:12]}...).",
    }

    # Emitir inicio imediatamente
    yield {
        "tipo": "inicio",
        "n_hits": len(resultados),
        "contexto_chars": 0,
        "fontes": [fonte_card],
    }

    # Fase 1: Emitir deltas do cartão determinístico
    for i in range(0, len(texto_cartao), tamanho_delta):
        yield {"tipo": "delta", "texto": texto_cartao[i : i + tamanho_delta]}

    # Fase 2: Síntese explicativa validada
    all_claims = []
    for p in packs:
        all_claims.extend(p.claims)
    fact_pack = FactPack(
        claims=all_claims,
        periodo_extenso=packs[0].periodo_extenso if packs else "",
        coorte=packs[0].coorte if packs else "",
    )

    if len(resultados) == 1:
        texto_sintese, guard_verdict = _gerar_sintese_com_guard(
            pergunta, fact_pack, resultados[0], cliente_llm=cliente_llm
        )
    else:
        partes_sintese = [_gerar_fallback_determinista(packs[i], resultados[i]) for i in range(len(resultados))]
        texto_sintese_candidato = " ".join(p for p in partes_sintese if p)
        guard = ClaimsGuard(fact_pack)
        verdict = guard.verificar(texto_sintese_candidato)
        texto_sintese = texto_sintese_candidato
        guard_verdict = verdict

    if texto_sintese:
        separador = "\n\n"
        yield {"tipo": "delta", "texto": separador}
        for i in range(0, len(texto_sintese), tamanho_delta):
            yield {"tipo": "delta", "texto": texto_sintese[i : i + tamanho_delta]}

    resposta_completa = _compor_resposta_analitica(texto_cartao, texto_sintese)

    yield {
        "tipo": "fim",
        "resposta": resposta_completa,
        "selo": selo,
        "guard": guard_verdict.como_dict(),
    }
