"""Liberação documental experimental; não certificação clínica."""
from .contratos import Evidencia, Exemplo, Familia
from .validacao import validar_estrutura


def motivos_bloqueio(ex: Exemplo, evidencias: list[Evidencia]) -> list[str]:
    evidencias_por_id = {e.id: e for e in evidencias}
    motivos = []
    if ex.revisao.estado == "rascunho":
        motivos.append("revisao_rascunho")
    if ex.pendencias:
        motivos.append("pendencias_autorais")
    if any(evidencias_por_id[ref].conferencia != "conferida" for ref in ex.evidencia_ids):
        motivos.append("evidencia_pendente")
    if ex.razao_limitacao == "ausencia_local" and ex.disponibilidade.estado != "indisponivel":
        motivos.append("ausencia_local_nao_comprovada")
    return motivos


def particionar(
    exemplos: list[Exemplo], familias: list[Familia], evidencias: list[Evidencia],
) -> dict[str, list[Exemplo]]:
    validar_estrutura(exemplos, familias, evidencias)
    familias_por_id = {f.id: f for f in familias}
    saida = {k: [] for k in ("treino", "desenvolvimento", "teste", "quarentena")}
    for ex in sorted(exemplos, key=lambda e: e.id):
        familia = familias_por_id[ex.familia_id]
        liberado = not motivos_bloqueio(ex, evidencias)
        saida[familia.particao if liberado else "quarentena"].append(ex)
    return saida
