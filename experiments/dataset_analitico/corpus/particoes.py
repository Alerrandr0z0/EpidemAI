"""Validador estrito de partições, proveniência e invariância de bordas para o NLU v7 (K5)."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from epidemai.nlu.canon_trecho_nlu import trecho_canonico
from .saneamento_bordas import trecho_saneado_v6
from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, decisoes_para_versao
from epidemai.nlu.grafos_nlu import TOPOLOGIAS, classificar_topologia_componentes, ordenar_dependencias

PAPEIS_V7 = ("treino", "dev_interno", "dev_calibracao", "holdout_externo")
PAPEIS = PAPEIS_V7
DECISOES_K5 = decisoes_para_versao("2.0.0")

ORIGEM_LEGADO_K5 = "v6_treino_revisado_k5"
ORIGEM_LEGADO_MIGRADO_K5 = "v6_treino_migrado_k5"
ORIGENS_LEGADO_K5 = frozenset({ORIGEM_LEGADO_K5, ORIGEM_LEGADO_MIGRADO_K5})
ORIGENS_DADO_V7 = frozenset({"v6_legado", "v7_sintese_manual", "v7_par_minimo", "v7_sintese_negativa", "v7_sintese"})

_PAPEIS_ACEITOS_MANIFESTO = {
    "treino": {"treino"},
    "dev_interno": {"dev_interno", "desenvolvimento"},
    "dev_calibracao": {"dev_calibracao", "desenvolvimento"},
    "holdout_externo": {"holdout_externo"},
}


def _texto(valor: Any) -> bool:
    return isinstance(valor, str) and bool(valor.strip())


def _validar_sha256(valor: Any, *, contexto: str = "sha256") -> str:
    if not isinstance(valor, str) or len(valor) != 64 or any(c not in "0123456789abcdef" for c in valor):
        raise ValueError(f"{contexto} inválido")
    return valor


def _ler_bytes_regular(
    caminho: Path,
    *,
    raiz: Path | None = None,
    permitir_hardlinks: bool = False,
) -> bytes:
    caminho = Path(caminho)
    if caminho.is_symlink():
        raise ValueError(f"symlink não permitido: {caminho}")
    if not caminho.is_file() or (not permitir_hardlinks and caminho.stat().st_nlink != 1):
        raise ValueError(f"arquivo ausente ou não regular: {caminho}")
    if raiz is not None:
        raiz_ref = Path(raiz)
        raiz_res = raiz_ref.resolve()
        res = caminho.resolve()
        if res != raiz_res and raiz_res not in res.parents:
            raise ValueError(f"caminho fora da raiz: {caminho}")
        atual = caminho
        while atual != raiz_ref and atual != atual.parent:
            if atual.is_symlink():
                raise ValueError(f"symlink no caminho não permitido: {atual}")
            atual = atual.parent
    return caminho.read_bytes()


def _caminho_seguro_relativo(
    base: Path,
    caminho_rel: Any,
    *,
    permitir_hardlinks: bool = False,
) -> Path:
    if not _texto(caminho_rel):
        raise ValueError("caminho relativo inválido ou vazio")
    relativo = Path(caminho_rel)
    if relativo.is_absolute() or ".." in relativo.parts:
        raise ValueError(f"caminho fora da base: {caminho_rel}")
    atual = Path(base)
    for parte in relativo.parts:
        atual = atual / parte
        if atual.is_symlink():
            raise ValueError(f"symlink em caminho relativo não permitido: {caminho_rel}")
    base_res = Path(base).resolve()
    alvo = Path(base) / relativo
    alvo_res = alvo.resolve()
    if alvo_res != base_res and base_res not in alvo_res.parents:
        raise ValueError(f"caminho resolve fora da base: {caminho_rel}")
    if not alvo.is_file() or (not permitir_hardlinks and alvo.stat().st_nlink != 1):
        raise ValueError(f"arquivo ausente ou não regular: {caminho_rel}")
    return alvo


def carregar_dados_estruturados(
    caminho: Path,
    *,
    raiz: Path | None = None,
    permitir_hardlinks: bool = False,
) -> Any:
    """Lê JSON, JSONL ou YAML de arquivo regular estrito sem seguir symlinks."""
    caminho = Path(caminho)
    conteudo = _ler_bytes_regular(caminho, raiz=raiz, permitir_hardlinks=permitir_hardlinks).decode("utf-8")
    sufixo = caminho.suffix.lower()
    if sufixo == ".json":
        return json.loads(conteudo)
    if sufixo == ".jsonl":
        return [json.loads(linha) for linha in conteudo.replace("\r\n", "\n").split("\n") if linha.strip()]
    if sufixo in {".yaml", ".yml"}:
        return yaml.safe_load(conteudo)
    raise ValueError(f"extensão não suportada para leitura estrita: {caminho.suffix}")


def _carregar_proveniencias_brutas(
    proveniencias: Path | dict[str, Path] | dict[str, dict],
    *,
    raiz: Path | None = None,
    permitir_hardlinks: bool = False,
) -> dict[str, dict]:
    if isinstance(proveniencias, Path):
        bruto = carregar_dados_estruturados(proveniencias, raiz=raiz, permitir_hardlinks=permitir_hardlinks)
        return _normalizar_mapa_proveniencias(bruto)
    if isinstance(proveniencias, dict) and set(proveniencias) <= set(PAPEIS_V7) and all(
        isinstance(v, (Path, str)) for v in proveniencias.values()
    ):
        combinado: dict[str, dict] = {}
        for papel, origem in proveniencias.items():
            if isinstance(origem, str):
                raise ValueError(f"proveniência para {papel} deve usar Path explícito, não str livre")
            mapa = _normalizar_mapa_proveniencias(
                carregar_dados_estruturados(origem, raiz=raiz, permitir_hardlinks=permitir_hardlinks),
            )
            for id_, reg in mapa.items():
                if id_ in combinado:
                    raise ValueError(f"ID duplicado em proveniências: {id_}")
                combinado[id_] = reg
        return combinado
    if isinstance(proveniencias, dict):
        return {str(k): dict(v) for k, v in proveniencias.items()}
    raise ValueError("formato de proveniências inválido")


def _normalizar_mapa_proveniencias(bruto: Any) -> dict[str, dict]:
    if isinstance(bruto, dict):
        if "registros" in bruto and isinstance(bruto["registros"], list):
            bruto = bruto["registros"]
        elif all(isinstance(v, dict) for v in bruto.values()):
            saida: dict[str, dict] = {}
            for k, v in bruto.items():
                if not _texto(k):
                    raise ValueError("ID vazio no mapa de proveniência")
                reg = dict(v)
                reg.setdefault("id", k)
                saida[k] = reg
            return saida
        else:
            raise ValueError("objeto de proveniência inválido")
    if isinstance(bruto, list):
        saida = {}
        for item in bruto:
            if not isinstance(item, dict) or not _texto(item.get("id")):
                raise ValueError("registro de proveniência sem id")
            id_ = item["id"]
            if id_ in saida:
                raise ValueError(f"id duplicado em proveniências: {id_}")
            saida[id_] = dict(item)
        return saida
    raise ValueError("estrutura de proveniências inválida")


def _validar_evidencia_legado(evidencia: Any) -> None:
    if not isinstance(evidencia, dict):
        raise ValueError("origem legada K5 exige evidencia_legado")
    arquivo = evidencia.get("arquivo")
    if not _texto(arquivo) or Path(arquivo).is_absolute() or ".." in Path(arquivo).parts:
        raise ValueError("evidencia_legado.arquivo inválido")
    _validar_sha256(evidencia.get("sha256"), contexto="evidencia_legado.sha256")
    _validar_sha256(evidencia.get("anotacao_k4_sha256"), contexto="evidencia_legado.anotacao_k4_sha256")


def _validar_evidencia_revisao(evidencia: Any) -> None:
    if not isinstance(evidencia, dict) or not _texto(evidencia.get("revisor")):
        raise ValueError("evidencia_revisao exige revisor preenchido")
    autor = evidencia.get("autor")
    if _texto(autor) and autor.strip() == evidencia["revisor"].strip():
        raise ValueError("revisor deve ser distinto do autor em evidencia_revisao")


def _validar_campos_ortogonais_proveniencia(anotacao_id: str, prov: dict) -> None:
    if "origem_dado" in prov:
        origem_dado = prov["origem_dado"]
        if not _texto(origem_dado) or origem_dado not in ORIGENS_DADO_V7:
            raise ValueError(f"origem_dado inválida em {anotacao_id}: {origem_dado!r}")
    if "metodo_validacao" in prov and not _texto(prov["metodo_validacao"]):
        raise ValueError(f"metodo_validacao inválido em {anotacao_id}")
    if "revisao_humana" in prov and not isinstance(prov["revisao_humana"], bool):
        raise ValueError(f"revisao_humana deve ser booleano em {anotacao_id}")


def _validar_proveniencia_item(papel: str, anotacao: AnotacaoNLU, prov: dict) -> tuple[str, str | None, str | None]:
    if not isinstance(prov, dict):
        raise ValueError(f"proveniência inválida para {anotacao.id}")
    if "id" in prov and prov["id"] != anotacao.id:
        raise ValueError(f"id divergente na proveniência de {anotacao.id}")
    if prov.get("familia_id") != anotacao.familia_id:
        raise ValueError(f"familia_id divergente na proveniência de {anotacao.id}")
    origem = prov.get("origem")
    if not _texto(origem):
        raise ValueError(f"origem ausente na proveniência de {anotacao.id}")
    _validar_campos_ortogonais_proveniencia(anotacao.id, prov)

    raiz_id = prov.get("raiz_id")
    template_id = prov.get("template_id")
    if origem in ORIGENS_LEGADO_K5:
        if papel != "treino":
            raise ValueError(f"origem legada {origem!r} não é permitida fora de treino ({papel})")
        if raiz_id is not None or template_id is not None:
            raise ValueError(f"origem legada {origem!r} exige raiz_id=None e template_id=None")
        _validar_evidencia_legado(prov.get("evidencia_legado"))
        if origem == ORIGEM_LEGADO_K5:
            _validar_evidencia_revisao(prov.get("evidencia_revisao"))
        elif prov.get("evidencia_revisao") is not None:
            _validar_evidencia_revisao(prov.get("evidencia_revisao"))
        return origem, None, None

    if not _texto(raiz_id) or not _texto(template_id):
        raise ValueError(f"anotação v7 nativa {anotacao.id} exige raiz_id e template_id válidos")
    _validar_evidencia_revisao(prov.get("evidencia_revisao"))
    return origem, str(raiz_id), str(template_id)


def _norm_texto(texto: str) -> str:
    return " ".join(unicodedata.normalize("NFC", texto).split()).casefold()


def _extrair_texto_historico(turno: Any) -> str:
    if isinstance(turno, str):
        return turno
    return str(getattr(turno, "pergunta", ""))


def _texto_fonte_anotacao(anotacao: AnotacaoNLU, fonte: str) -> str:
    if fonte == "pergunta":
        return anotacao.entrada.pergunta
    if fonte.startswith("historico:"):
        idx = int(fonte.split(":", 1)[1])
        if 0 <= idx < len(anotacao.entrada.historico):
            return _extrair_texto_historico(anotacao.entrada.historico[idx])
    raise ValueError(f"fonte inválida {fonte!r} em {anotacao.id}")


def _ordem_fonte(fonte: str) -> tuple[int, int]:
    if fonte.startswith("historico:"):
        return 0, int(fonte.split(":", 1)[1])
    return 1, 0


def _checar_nfc_e_limites(anotacao: AnotacaoNLU) -> None:
    if not unicodedata.is_normalized("NFC", anotacao.entrada.pergunta):
        raise ValueError(f"pergunta fora de normalização Unicode NFC em {anotacao.id}")
    for turno in anotacao.entrada.historico:
        txt_h = _extrair_texto_historico(turno)
        if txt_h and not unicodedata.is_normalized("NFC", txt_h):
            raise ValueError(f"historico fora de normalização Unicode NFC em {anotacao.id}")
    for comp in anotacao.componentes:
        if not unicodedata.is_normalized("NFC", comp.trecho.texto):
            raise ValueError(f"trecho fora de normalização Unicode NFC em {anotacao.id}/{comp.id}")
        alvo_txt = _texto_fonte_anotacao(anotacao, comp.trecho.fonte)
        if comp.trecho.inicio < 0 or comp.trecho.fim > len(alvo_txt) or comp.trecho.inicio >= comp.trecho.fim:
            raise ValueError(f"offsets em Unicode code points inválidos em {anotacao.id}/{comp.id}")


def _validar_dependencias_e_contar_reversas(anotacao: AnotacaoNLU) -> tuple[int, int]:
    ids_comp = {comp.id for comp in anotacao.componentes}
    grafo = {comp.id: list(comp.depende_de) for comp in anotacao.componentes}
    for comp in anotacao.componentes:
        for dep in comp.depende_de:
            if dep == comp.id or dep not in ids_comp:
                raise ValueError(f"dependência inválida {dep!r} em {anotacao.id}/{comp.id}")
    ordenar_dependencias(grafo)
    ordem_discurso = sorted(
        anotacao.componentes,
        key=lambda c: (*_ordem_fonte(c.trecho.fonte), c.trecho.inicio, c.trecho.fim),
    )
    pos = {comp.id: idx for idx, comp in enumerate(ordem_discurso)}
    arestas_total = 0
    arestas_reversas = 0
    for comp in ordem_discurso:
        for dep in comp.depende_de:
            arestas_total += 1
            if pos[dep] > pos[comp.id]:
                arestas_reversas += 1
    return arestas_total, arestas_reversas


def _tem_preambulo(anotacao: AnotacaoNLU) -> bool:
    comps_perg = [c for c in anotacao.componentes if c.trecho.fonte == "pergunta"]
    if not comps_perg:
        return False
    primeiro = min(c.trecho.inicio for c in comps_perg)
    return bool(anotacao.entrada.pergunta[:primeiro].strip())


def _validar_anotacao_k5(anotacao: AnotacaoNLU) -> tuple[str | None, str, int, int, list[str]]:
    if anotacao.versao != "2.0.0":
        raise ValueError(f"versão K5 '2.0.0' exigida em {anotacao.id}, obtida {anotacao.versao!r}")
    _checar_nfc_e_limites(anotacao)

    ordenados = sorted(
        anotacao.componentes,
        key=lambda c: (0 if c.trecho.fonte == "pergunta" else 1, c.trecho.inicio, c.trecho.fim),
    )
    prev_fim_por_fonte: dict[str, int] = {}
    for comp in ordenados:
        if comp.decisao not in DECISOES_K5:
            raise ValueError(f"decisão inválida para K5 em {anotacao.id}/{comp.id}: {comp.decisao!r}")
        if not trecho_canonico(anotacao.entrada, comp.trecho):
            raise ValueError(f"trecho não canônico em {anotacao.id}/{comp.id}: {comp.trecho.texto!r}")
        prev_fim = prev_fim_por_fonte.get(comp.trecho.fonte, 0)
        if not trecho_saneado_v6(anotacao.entrada, comp.trecho, prev_fim):
            raise ValueError(f"trecho não saneado em {anotacao.id}/{comp.id}: {comp.trecho.texto!r}")
        prev_fim_por_fonte[comp.trecho.fonte] = comp.trecho.fim

    arestas_total, arestas_reversas = _validar_dependencias_e_contar_reversas(anotacao)
    topo = classificar_topologia_componentes(anotacao.componentes, esclarecimento=anotacao.esclarecimento)
    decisao_indice: str | None = None
    if ordenados and anotacao.esclarecimento is None:
        decisao_indice = ordenados[0].decisao
    return decisao_indice, topo, arestas_total, arestas_reversas, [c.decisao for c in ordenados]


def _chave_superficial(anotacao: AnotacaoNLU) -> tuple[str, tuple[str, ...]]:
    hist = tuple(_norm_texto(_extrair_texto_historico(t)) for t in anotacao.entrada.historico)
    return _norm_texto(anotacao.entrada.pergunta), hist


def _acumular_item_papel_v7(
    item: Any,
    papel: str,
    *,
    proveniencias: dict[str, dict],
    ids_vistos: set[str],
    chaves_superficiais: set[tuple[str, tuple[str, ...]]],
    raizes_papel: set[str],
    templates_papel: set[str],
    familias_papel: set[str],
    perguntas_papel: set[str],
    topologias: dict[str, int],
    origens: Counter[str],
    fams_por_topologia: dict[str, set[str]],
    decisoes_exemplo: dict[str, int],
    decisoes_comp: dict[str, int],
    por_componentes: Counter[str],
    celulas_3d: Counter[str],
    fams_por_decisao: dict[str, set[str]],
    fams_por_aridade: dict[str, set[str]],
    preambulo_x_decisao: dict[str, dict[str, int]],
    historico_x_decisao: dict[str, dict[str, int]],
    origem_dado_x_decisao: dict[str, dict[str, int]],
    contadores: dict[str, int],
    permitir_duplicatas_superficiais: bool,
) -> None:
    anotacao = item if isinstance(item, AnotacaoNLU) else AnotacaoNLU.model_validate(item)
    if anotacao.id in ids_vistos:
        raise ValueError(f"ID duplicado entre ou dentro das partições: {anotacao.id}")
    ids_vistos.add(anotacao.id)
    if anotacao.id not in proveniencias:
        raise ValueError(f"proveniência ausente para {anotacao.id}")
    chave_sup = _chave_superficial(anotacao)
    if not permitir_duplicatas_superficiais and chave_sup in chaves_superficiais:
        raise ValueError(f"entrada superficial duplicada na partição {papel}: {anotacao.id}")
    chaves_superficiais.add(chave_sup)

    prov = proveniencias[anotacao.id]
    origem, raiz_id, template_id = _validar_proveniencia_item(papel, anotacao, prov)
    origens[origem] += 1
    if raiz_id is not None:
        raizes_papel.add(raiz_id)
    else:
        contadores["legado_sem_raiz"] += 1
    if template_id is not None:
        templates_papel.add(template_id)

    familias_papel.add(anotacao.familia_id)
    perguntas_papel.add(_norm_texto(anotacao.entrada.pergunta))
    dec_idx, topo, tot_e, rev_e, decs_c = _validar_anotacao_k5(anotacao)
    topologias[topo] += 1
    fams_por_topologia[topo].add(anotacao.familia_id)
    contadores["arestas_total"] += tot_e
    contadores["arestas_reversas"] += rev_e

    if not anotacao.componentes or anotacao.esclarecimento is not None:
        contadores["globais"] += 1
        return
    contadores["representaveis"] += 1
    assert dec_idx is not None
    ar_str = str(len(anotacao.componentes))
    decisoes_exemplo[dec_idx] += 1
    por_componentes[ar_str] += 1
    celulas_3d[f"{dec_idx}|{ar_str}|{topo}"] += 1
    fams_por_decisao[dec_idx].add(anotacao.familia_id)
    fams_por_aridade[ar_str].add(anotacao.familia_id)
    preambulo_x_decisao[dec_idx]["com" if _tem_preambulo(anotacao) else "sem"] += 1
    historico_x_decisao[dec_idx]["com" if anotacao.entrada.historico else "sem"] += 1
    origem_dado_x_decisao[str(prov.get("origem_dado", origem))][dec_idx] += 1
    for dc in decs_c:
        decisoes_comp[dc] += 1


def _processar_papel_v7(
    papel: str,
    lote: list[Any],
    *,
    proveniencias: dict[str, dict],
    ids_vistos: set[str],
    familias_papel: set[str],
    raizes_papel: set[str],
    perguntas_papel: set[str],
    permitir_duplicatas_superficiais: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    decisoes_exemplo = dict.fromkeys(DECISOES_K5, 0)
    decisoes_comp = dict.fromkeys(DECISOES_K5, 0)
    topologias = dict.fromkeys(TOPOLOGIAS, 0)
    por_componentes: Counter[str] = Counter()
    celulas_3d: Counter[str] = Counter()
    origens: Counter[str] = Counter()
    templates_papel: set[str] = set()
    chaves_superficiais: set[tuple[str, tuple[str, ...]]] = set()
    fams_por_decisao: dict[str, set[str]] = defaultdict(set)
    fams_por_aridade: dict[str, set[str]] = defaultdict(set)
    fams_por_topologia: dict[str, set[str]] = defaultdict(set)
    preambulo_x_decisao: dict[str, dict[str, int]] = defaultdict(lambda: {"sem": 0, "com": 0})
    historico_x_decisao: dict[str, dict[str, int]] = defaultdict(lambda: {"sem": 0, "com": 0})
    origem_dado_x_decisao: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    contadores = {"globais": 0, "representaveis": 0, "arestas_total": 0, "arestas_reversas": 0, "legado_sem_raiz": 0}

    for item in lote:
        _acumular_item_papel_v7(
            item,
            papel,
            proveniencias=proveniencias,
            ids_vistos=ids_vistos,
            chaves_superficiais=chaves_superficiais,
            raizes_papel=raizes_papel,
            templates_papel=templates_papel,
            familias_papel=familias_papel,
            perguntas_papel=perguntas_papel,
            topologias=topologias,
            origens=origens,
            fams_por_topologia=fams_por_topologia,
            decisoes_exemplo=decisoes_exemplo,
            decisoes_comp=decisoes_comp,
            por_componentes=por_componentes,
            celulas_3d=celulas_3d,
            fams_por_decisao=fams_por_decisao,
            fams_por_aridade=fams_por_aridade,
            preambulo_x_decisao=preambulo_x_decisao,
            historico_x_decisao=historico_x_decisao,
            origem_dado_x_decisao=origem_dado_x_decisao,
            contadores=contadores,
            permitir_duplicatas_superficiais=permitir_duplicatas_superficiais,
        )

    globais = contadores["globais"]
    representaveis = contadores["representaveis"]
    arestas_total = contadores["arestas_total"]
    arestas_reversas = contadores["arestas_reversas"]
    legado_sem_raiz = contadores["legado_sem_raiz"]
    proporcao_reversas = (arestas_reversas / arestas_total) if arestas_total else 0.0
    comp_ord = dict(sorted(por_componentes.items(), key=lambda par: int(par[0])))
    dist = {
        "total": len(lote),
        "representaveis": representaveis,
        "globais": globais,
        "decisoes": decisoes_exemplo,
        "decisoes_componentes": decisoes_comp,
        "por_componentes": comp_ord,
        "por_componentes_representaveis": comp_ord,
        "topologias": topologias,
        "celulas_3d": dict(sorted(celulas_3d.items())),
        "familias_por_decisao": {d: len(fams_por_decisao.get(d, set())) for d in DECISOES_K5},
        "familias_por_aridade": {k: len(v) for k, v in sorted(fams_por_aridade.items(), key=lambda par: int(par[0]))},
        "familias_por_topologia": {t: len(fams_por_topologia.get(t, set())) for t in TOPOLOGIAS},
        "contingencias": {
            "preambulo_x_decisao": {d: dict(preambulo_x_decisao[d]) for d in DECISOES_K5},
            "historico_x_decisao": {d: dict(historico_x_decisao[d]) for d in DECISOES_K5},
            "origem_dado_x_decisao": {o: dict(cont) for o, cont in sorted(origem_dado_x_decisao.items())},
        },
        "arestas_total": arestas_total,
        "arestas_reversas": arestas_reversas,
        "proporcao_arestas_reversas": proporcao_reversas,
        "familias": len(familias_papel),
        "raizes": len(raizes_papel),
        "templates": len(templates_papel),
    }
    det_prov = {
        "origens": dict(origens),
        "raizes_unicas": sorted(raizes_papel),
        "templates_unicos": sorted(templates_papel),
        "legado_sem_raiz": legado_sem_raiz,
    }
    return dist, det_prov


def validar_corpus_v7(
    anotacoes_por_papel: dict[str, list[AnotacaoNLU]],
    *,
    proveniencias: dict[str, dict],
    permitir_duplicatas_superficiais: bool = False,
) -> dict[str, Any]:
    """Valida invariantes K5, segregação estrita, bordas saneadas e proveniência."""
    if set(anotacoes_por_papel) != set(PAPEIS_V7):
        raise ValueError(f"partições exigidas são {PAPEIS_V7}, obtidas {tuple(anotacoes_por_papel)}")
    if not isinstance(proveniencias, dict):
        raise ValueError("mapa de proveniências é obrigatório")

    ids_vistos: set[str] = set()
    familias_por_papel: dict[str, set[str]] = {p: set() for p in PAPEIS_V7}
    raizes_por_papel: dict[str, set[str]] = {p: set() for p in PAPEIS_V7}
    perguntas_por_papel: dict[str, set[str]] = {p: set() for p in PAPEIS_V7}
    distribuicoes: dict[str, dict[str, Any]] = {}
    detalhes_proveniencia: dict[str, dict[str, Any]] = {}

    for papel in PAPEIS_V7:
        dist, det_prov = _processar_papel_v7(
            papel,
            anotacoes_por_papel[papel],
            proveniencias=proveniencias,
            ids_vistos=ids_vistos,
            familias_papel=familias_por_papel[papel],
            raizes_papel=raizes_por_papel[papel],
            perguntas_papel=perguntas_por_papel[papel],
            permitir_duplicatas_superficiais=permitir_duplicatas_superficiais,
        )
        distribuicoes[papel] = dist
        detalhes_proveniencia[papel] = det_prov

    from itertools import combinations

    for a, b in combinations(PAPEIS_V7, 2):
        fam_comum = familias_por_papel[a] & familias_por_papel[b]
        if fam_comum:
            raise ValueError(f"família cruza {a} e {b}: {sorted(fam_comum)[:3]}")
        raiz_comum = raizes_por_papel[a] & raizes_por_papel[b]
        if raiz_comum:
            raise ValueError(f"raiz cruza {a} e {b}: {sorted(raiz_comum)[:3]}")
        perg_comum = perguntas_por_papel[a] & perguntas_por_papel[b]
        if perg_comum:
            raise ValueError(f"pergunta superficial cruza {a} e {b}")

    return {
        "versao": "2.0.0",
        "papeis": list(PAPEIS_V7),
        "distribuicoes": distribuicoes,
        "proveniencia": detalhes_proveniencia,
    }


def _carregar_anotacoes_manifesto(
    base: Path,
    papel: str,
    entrada_manifesto: Path | tuple[Path, str],
    *,
    permitir_hardlinks: bool = False,
) -> list[AnotacaoNLU]:
    if isinstance(entrada_manifesto, tuple):
        caminho_man, sha_esp = entrada_manifesto
        bytes_man = _ler_bytes_regular(caminho_man, permitir_hardlinks=permitir_hardlinks)
        if hashlib.sha256(bytes_man).hexdigest() != _validar_sha256(sha_esp, contexto="sha256_manifesto"):
            raise ValueError(f"SHA-256 do manifesto divergente em {papel}")
        manifesto = json.loads(bytes_man.decode("utf-8"))
    else:
        manifesto = carregar_dados_estruturados(entrada_manifesto, permitir_hardlinks=permitir_hardlinks)

    if not isinstance(manifesto, dict) or not isinstance(manifesto.get("arquivos"), list) or not manifesto["arquivos"]:
        raise ValueError(f"manifesto inválido em {papel}")

    anotacoes: list[AnotacaoNLU] = []
    for arq in manifesto["arquivos"]:
        if not isinstance(arq, dict):
            raise ValueError(f"entrada inválida no manifesto de {papel}")
        papel_arq = arq.get("papel")
        if papel_arq not in _PAPEIS_ACEITOS_MANIFESTO[papel]:
            raise ValueError(f"papel incompatível no manifesto de {papel}: {papel_arq!r}")
        caminho_dados = _caminho_seguro_relativo(base, arq.get("caminho"), permitir_hardlinks=permitir_hardlinks)
        conteudo = _ler_bytes_regular(caminho_dados, raiz=base, permitir_hardlinks=permitir_hardlinks)
        sha_arq = _validar_sha256(arq.get("sha256"), contexto="sha256_dados")
        if hashlib.sha256(conteudo).hexdigest() != sha_arq:
            raise ValueError(f"SHA-256 dos dados divergente em {papel}: {arq.get('caminho')}")
        lote = [
            AnotacaoNLU.model_validate_json(linha)
            for linha in conteudo.decode("utf-8").replace("\r\n", "\n").split("\n")
            if linha.strip()
        ]
        ids_esp = arq.get("ids")
        fams_esp = arq.get("familias")
        if (
            not isinstance(ids_esp, list)
            or not isinstance(fams_esp, list)
            or len({a.id for a in lote}) != len(lote)
            or {a.id for a in lote} != set(ids_esp)
            or {a.familia_id for a in lote} != set(fams_esp)
        ):
            raise ValueError(f"metadados ids/familias divergem do JSONL em {papel}")
        anotacoes.extend(lote)
    return anotacoes


def validar_particoes_v7(
    base: Path,
    *,
    manifestos: dict[str, Path | tuple[Path, str]],
    proveniencias: Path | dict[str, Path] | dict[str, dict],
    permitir_hardlinks: bool = False,
) -> dict[str, Any]:
    """Carrega manifestos com checagem estrita de arquivos/SHA-256 e valida as partições v7."""
    base = Path(base)
    if set(manifestos) != set(PAPEIS_V7):
        raise ValueError(f"manifestos exigidos para {PAPEIS_V7}, obtidos {tuple(manifestos)}")
    anotacoes_por_papel = {
        papel: _carregar_anotacoes_manifesto(base, papel, manifestos[papel], permitir_hardlinks=permitir_hardlinks)
        for papel in PAPEIS_V7
    }
    mapa_prov = _carregar_proveniencias_brutas(proveniencias, raiz=base, permitir_hardlinks=permitir_hardlinks)
    return validar_corpus_v7(anotacoes_por_papel, proveniencias=mapa_prov)
