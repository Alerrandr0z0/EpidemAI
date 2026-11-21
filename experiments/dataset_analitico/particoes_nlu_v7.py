"""Validador estrito de partições, proveniência e invariância de bordas para o NLU v7 (K5)."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from epidemai.nlu.canon_trecho_nlu import trecho_canonico, trecho_saneado_v6
from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, decisoes_para_versao
from epidemai.nlu.grafos_nlu import TOPOLOGIAS, classificar_topologia_componentes

PAPEIS_V7 = ("treino", "dev_interno", "dev_calibracao", "holdout_externo")
PAPEIS = PAPEIS_V7
DECISOES_K5 = decisoes_para_versao("2.0.0")

ORIGEM_LEGADO_K5 = "v6_treino_revisado_k5"
ORIGEM_LEGADO_MIGRADO_K5 = "v6_treino_migrado_k5"
ORIGENS_LEGADO_K5 = frozenset({ORIGEM_LEGADO_K5, ORIGEM_LEGADO_MIGRADO_K5})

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


def _ler_bytes_regular(caminho: Path, *, raiz: Path | None = None) -> bytes:
    caminho = Path(caminho)
    if caminho.is_symlink():
        raise ValueError(f"symlink não permitido: {caminho}")
    if not caminho.is_file() or caminho.stat().st_nlink != 1:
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


def _caminho_seguro_relativo(base: Path, caminho_rel: Any) -> Path:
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
    if not alvo.is_file() or alvo.stat().st_nlink != 1:
        raise ValueError(f"arquivo ausente ou não regular: {caminho_rel}")
    return alvo


def carregar_dados_estruturados(caminho: Path, *, raiz: Path | None = None) -> Any:
    """Lê JSON, JSONL ou YAML de arquivo regular estrito sem seguir symlinks."""
    caminho = Path(caminho)
    conteudo = _ler_bytes_regular(caminho, raiz=raiz).decode("utf-8")
    sufixo = caminho.suffix.lower()
    if sufixo == ".json":
        return json.loads(conteudo)
    if sufixo == ".jsonl":
        return [json.loads(linha) for linha in conteudo.splitlines() if linha.strip()]
    if sufixo in {".yaml", ".yml"}:
        return yaml.safe_load(conteudo)
    raise ValueError(f"extensão não suportada para leitura estrita: {caminho.suffix}")


def _carregar_proveniencias_brutas(
    proveniencias: Path | dict[str, Path] | dict[str, dict],
    *,
    raiz: Path | None = None,
) -> dict[str, dict]:
    if isinstance(proveniencias, Path):
        bruto = carregar_dados_estruturados(proveniencias, raiz=raiz)
        return _normalizar_mapa_proveniencias(bruto)
    if isinstance(proveniencias, dict) and set(proveniencias) <= set(PAPEIS_V7) and all(
        isinstance(v, (Path, str)) for v in proveniencias.values()
    ):
        combinado: dict[str, dict] = {}
        for papel, origem in proveniencias.items():
            if isinstance(origem, str):
                raise ValueError(f"proveniência para {papel} deve usar Path explícito, não str livre")
            mapa = _normalizar_mapa_proveniencias(carregar_dados_estruturados(origem, raiz=raiz))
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
    return " ".join(texto.split()).casefold()


def _validar_anotacao_k5(anotacao: AnotacaoNLU) -> tuple[str | None, str, int, int, list[str]]:
    if anotacao.versao != "2.0.0":
        raise ValueError(f"versão K5 '2.0.0' exigida em {anotacao.id}, obtida {anotacao.versao!r}")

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

    ordem_discurso = sorted(
        anotacao.componentes,
        key=lambda c: (0 if c.trecho.fonte == "historico" else 1, c.trecho.inicio, c.trecho.fim),
    )
    pos = {comp.id: idx for idx, comp in enumerate(ordem_discurso)}
    arestas_total = 0
    arestas_reversas = 0
    for comp in ordem_discurso:
        for dep in comp.depende_de:
            arestas_total += 1
            if pos[dep] > pos[comp.id]:
                arestas_reversas += 1

    topo = classificar_topologia_componentes(anotacao.componentes, esclarecimento=anotacao.esclarecimento)
    decisao_indice: str | None = None
    if ordenados and anotacao.esclarecimento is None:
        decisao_indice = ordenados[0].decisao
    return decisao_indice, topo, arestas_total, arestas_reversas, [c.decisao for c in ordenados]


def validar_corpus_v7(
    anotacoes_por_papel: dict[str, list[AnotacaoNLU]],
    *,
    proveniencias: dict[str, dict],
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
        lote = anotacoes_por_papel[papel]
        decisoes_exemplo = dict.fromkeys(DECISOES_K5, 0)
        decisoes_comp = dict.fromkeys(DECISOES_K5, 0)
        topologias = dict.fromkeys(TOPOLOGIAS, 0)
        por_componentes: Counter[str] = Counter()
        origens: Counter[str] = Counter()
        templates_papel: set[str] = set()
        globais = 0
        representaveis = 0
        arestas_total = 0
        arestas_reversas = 0
        legado_sem_raiz = 0

        for item in lote:
            anotacao = item if isinstance(item, AnotacaoNLU) else AnotacaoNLU.model_validate(item)
            if anotacao.id in ids_vistos:
                raise ValueError(f"ID duplicado entre ou dentro das partições: {anotacao.id}")
            ids_vistos.add(anotacao.id)
            if anotacao.id not in proveniencias:
                raise ValueError(f"proveniência ausente para {anotacao.id}")

            origem, raiz_id, template_id = _validar_proveniencia_item(papel, anotacao, proveniencias[anotacao.id])
            origens[origem] += 1
            if raiz_id is not None:
                raizes_por_papel[papel].add(raiz_id)
            else:
                legado_sem_raiz += 1
            if template_id is not None:
                templates_papel.add(template_id)

            familias_por_papel[papel].add(anotacao.familia_id)
            perguntas_por_papel[papel].add(_norm_texto(anotacao.entrada.pergunta))

            dec_idx, topo, tot_e, rev_e, decs_c = _validar_anotacao_k5(anotacao)
            topologias[topo] += 1
            arestas_total += tot_e
            arestas_reversas += rev_e

            if not anotacao.componentes or anotacao.esclarecimento is not None:
                globais += 1
            else:
                representaveis += 1
                assert dec_idx is not None
                decisoes_exemplo[dec_idx] += 1
                por_componentes[str(len(anotacao.componentes))] += 1
                for dc in decs_c:
                    decisoes_comp[dc] += 1

        proporcao_reversas = (arestas_reversas / arestas_total) if arestas_total else 0.0
        distribuicoes[papel] = {
            "total": len(lote),
            "representaveis": representaveis,
            "globais": globais,
            "decisoes": decisoes_exemplo,
            "decisoes_componentes": decisoes_comp,
            "por_componentes": dict(sorted(por_componentes.items(), key=lambda par: int(par[0]))),
            "por_componentes_representaveis": dict(sorted(por_componentes.items(), key=lambda par: int(par[0]))),
            "topologias": topologias,
            "arestas_total": arestas_total,
            "arestas_reversas": arestas_reversas,
            "proporcao_arestas_reversas": proporcao_reversas,
            "familias": len(familias_por_papel[papel]),
            "raizes": len(raizes_por_papel[papel]),
            "templates": len(templates_papel),
        }
        detalhes_proveniencia[papel] = {
            "origens": dict(origens),
            "raizes_unicas": sorted(raizes_por_papel[papel]),
            "templates_unicos": sorted(templates_papel),
            "legado_sem_raiz": legado_sem_raiz,
        }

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
) -> list[AnotacaoNLU]:
    if isinstance(entrada_manifesto, tuple):
        caminho_man, sha_esp = entrada_manifesto
        bytes_man = _ler_bytes_regular(caminho_man)
        if hashlib.sha256(bytes_man).hexdigest() != _validar_sha256(sha_esp, contexto="sha256_manifesto"):
            raise ValueError(f"SHA-256 do manifesto divergente em {papel}")
        manifesto = json.loads(bytes_man.decode("utf-8"))
    else:
        manifesto = carregar_dados_estruturados(entrada_manifesto)

    if not isinstance(manifesto, dict) or not isinstance(manifesto.get("arquivos"), list) or not manifesto["arquivos"]:
        raise ValueError(f"manifesto inválido em {papel}")

    anotacoes: list[AnotacaoNLU] = []
    for arq in manifesto["arquivos"]:
        if not isinstance(arq, dict):
            raise ValueError(f"entrada inválida no manifesto de {papel}")
        papel_arq = arq.get("papel")
        if papel_arq not in _PAPEIS_ACEITOS_MANIFESTO[papel]:
            raise ValueError(f"papel incompatível no manifesto de {papel}: {papel_arq!r}")
        caminho_dados = _caminho_seguro_relativo(base, arq.get("caminho"))
        conteudo = _ler_bytes_regular(caminho_dados, raiz=base)
        sha_arq = _validar_sha256(arq.get("sha256"), contexto="sha256_dados")
        if hashlib.sha256(conteudo).hexdigest() != sha_arq:
            raise ValueError(f"SHA-256 dos dados divergente em {papel}: {arq.get('caminho')}")
        lote = [
            AnotacaoNLU.model_validate_json(linha)
            for linha in conteudo.decode("utf-8").splitlines()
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
) -> dict[str, Any]:
    """Carrega manifestos com checagem estrita de arquivos/SHA-256 e valida as partições v7."""
    base = Path(base)
    if set(manifestos) != set(PAPEIS_V7):
        raise ValueError(f"manifestos exigidos para {PAPEIS_V7}, obtidos {tuple(manifestos)}")
    anotacoes_por_papel = {
        papel: _carregar_anotacoes_manifesto(base, papel, manifestos[papel])
        for papel in PAPEIS_V7
    }
    mapa_prov = _carregar_proveniencias_brutas(proveniencias, raiz=base)
    return validar_corpus_v7(anotacoes_por_papel, proveniencias=mapa_prov)
