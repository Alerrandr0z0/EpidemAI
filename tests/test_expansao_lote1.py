import json
import unicodedata
from pathlib import Path

from experiments.dataset_analitico.bio import exportar_joint
from experiments.dataset_analitico.contratos import Evidencia, Exemplo, Familia
from experiments.dataset_analitico.exportacao import Politica
from experiments.dataset_analitico.particoes import motivos_bloqueio, particionar

BASE_EXPANSAO = Path("data/dataset_analitico/expansao_lote1")
BASE_V0 = Path("data/dataset_analitico/v0")
BASE_V1 = Path("data/dataset_analitico/v1")

LIMIAR_SIMILARIDADE_LEVENSHTEIN = 0.80


def carregar_release(nome: str) -> list[Exemplo]:
    p = BASE_V1 / "release" / f"{nome}.jsonl"
    return [Exemplo.model_validate(json.loads(linha)) for linha in p.read_text().splitlines()]


def normalizar(texto: str) -> str:
    sem_acento = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return " ".join(sem_acento.lower().split())


def molde_semantico(texto: str) -> str:
    """Molde semântico: pergunta com valores instanciados (números/datas) mascarados."""
    sem_acento = normalizar(texto)
    saida = []
    for letra in sem_acento:
        saida.append("#" if letra.isdigit() else letra)
    return "".join(saida)


def levenshtein(a: str, b: str) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    anterior = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        atual = [i]
        for j, cb in enumerate(b, start=1):
            atual.append(min(anterior[j] + 1, atual[j - 1] + 1, anterior[j - 1] + (ca != cb)))
        anterior = atual
    return anterior[-1]


def similaridade(a: str, b: str) -> float:
    maior = max(len(a), len(b), 1)
    return 1.0 - levenshtein(a, b) / maior


def perguntas_principais(exemplos: list[Exemplo]) -> list[str]:
    return [ex.pergunta for ex in exemplos]


def carregar_lote1():
    p = BASE_EXPANSAO / "rascunhos.jsonl"
    return [Exemplo.model_validate(json.loads(linha)) for linha in p.read_text().splitlines()]


def carregar_familias_e_evidencias():
    fams = [Familia.model_validate(json.loads(linha)) for linha in (BASE_V0 / "familias.jsonl").read_text().splitlines()]
    evs = [Evidencia.model_validate(json.loads(linha)) for linha in (BASE_V0 / "evidencias.jsonl").read_text().splitlines()]
    return fams, evs


def test_lote1_tem_101_unidades_validas_no_contrato():
    lote1 = carregar_lote1()
    assert len(lote1) == 101
    assert len({x.id for x in lote1}) == 101
    for ex in lote1:
        assert ex.contrato_versao == "0.2.0"
        assert ex.politica_id == "sivep_nlu_piloto_02"
        assert ex.revisao.estado == "conferido_documentalmente"
        assert ex.revisao.responsavel is not None
        assert ex.revisao.metodo is not None


def test_spans_do_lote1_sao_validos_e_alinhados_no_bio():
    lote1 = carregar_lote1()
    pol = Politica.model_validate_json((BASE_V0 / "exports" / "politica.json").read_text())
    com_spans = [x for x in lote1 if x.spans]
    sem_spans = [x for x in lote1 if not x.spans]

    assert len(com_spans) == 90
    assert len(sem_spans) == 11
    # Todos os 11 sem spans são clínicos fora de escopo
    assert all(x.razao_limitacao == "fora_escopo_clinico" for x in sem_spans)

    for ex in com_spans:
        for s in ex.spans:
            assert ex.pergunta[s.inicio:s.fim] == s.texto
        joint = exportar_joint(ex, pol)
        cov = joint["cobertura"]
        assert cov["spans_alinhados"] == cov["spans_total"]
        assert cov["spans_total"] > 0
        assert not any(p["codigo"] in ("limite_desalinhado", "sobreposicao") for p in cov["problemas"])


def test_colisoes_com_desenvolvimento_e_teste_bloqueiam_quarentena():
    lote1 = carregar_lote1()
    fams_v0, evs_v0 = carregar_familias_e_evidencias()

    colisoes = [x for x in lote1 if any("colisao_cenario" in p or "colisao_molde" in p or "colisao_contexto_molde" in p for p in x.pendencias)]
    assert len(colisoes) == 29

    for ex in colisoes:
        bloqueios = motivos_bloqueio(ex, evs_v0)
        assert "pendencias_autorais" in bloqueios


def test_ranking_de_bairros_quarentenado_por_colisao_com_dev_fam04():
    lote1 = carregar_lote1()
    ex = next(x for x in lote1 if x.id == "exp1-077")
    assert "colisao_cenario_desenvolvimento_fam-04" in ex.pendencias


def test_v1_exportado_com_sucesso_e_manifesto_integro():
    from experiments.dataset_analitico.kaggle import verificar_exports

    v1_exports = Path("data/dataset_analitico/v1/exports")
    assert v1_exports.exists()
    resultado = verificar_exports(v1_exports)
    assert resultado["arquivos_verificados"] == 11
    assert resultado["contagens"]["generativo"] == {"treino": 107, "desenvolvimento": 13, "teste": 12}
    assert resultado["contagens"]["componentes"] == {"treino": 107, "desenvolvimento": 13, "teste": 12}
    assert resultado["contagens"]["joint"] == {"treino": 107, "desenvolvimento": 13, "teste": 12}


def test_particionamento_libera_apenas_candidatos_treino_sem_colisao():
    lote1 = carregar_lote1()
    fams_v0, evs_v0 = carregar_familias_e_evidencias()

    fams_ids = {f.id for f in fams_v0}
    fams_todas = list(fams_v0)
    for r in lote1:
        if r.familia_id not in fams_ids:
            fams_ids.add(r.familia_id)
            fams_todas.append(Familia(id=r.familia_id, cenario=f"Provisória {r.familia_id}", particao="treino"))

    partes = particionar(lote1, fams_todas, evs_v0)
    assert len(partes["treino"]) == 72
    assert len(partes["quarentena"]) == 29
    assert len(partes["desenvolvimento"]) == 0
    assert len(partes["teste"]) == 0

    # Todos os 72 liberados para treino pertencem a famílias de treino de v0
    fams_treino_v0 = {f.id for f in fams_v0 if f.particao == "treino"}
    for ex in partes["treino"]:
        assert ex.familia_id in fams_treino_v0
        assert not ex.pendencias

    # Dúvidas específicas resolvidas não podem permanecer quarentenadas
    resolviveis = [
        "exp1-003", "exp1-009", "exp1-013", "exp1-023", "exp1-035", "exp1-043", "exp1-044", "exp1-045",
        "exp1-046", "exp1-052", "exp1-070", "exp1-072", "exp1-075", "exp1-076",
        "exp1-082", "exp1-085", "exp1-092", "exp1-095", "exp1-097", "exp1-101",
    ]
    ids_treino = {x.id for x in partes["treino"]}
    assert all(cid in ids_treino for cid in resolviveis)


def test_conversa_do_lote1_esta_formalizada():
    lote1 = carregar_lote1()
    conv = [x for x in lote1 if x.conversa_id == "conv-l1-01"]
    ids = {x.id for x in conv}
    assert ids == {"exp1-072", "exp1-101"}
    turnos = {x.turno: x for x in conv}
    assert turnos[2].contexto == [turnos[1].pergunta]
    assert turnos[1].familia_id == turnos[2].familia_id == "fam-01"


def test_historico_com_molde_de_teste_bloqueia_exp1_073():
    lote1 = carregar_lote1()
    ex = next(x for x in lote1 if x.id == "exp1-073")
    assert "colisao_contexto_molde_teste_fam-10" in ex.pendencias


def test_particoes_de_avaliacao_v1_preservam_registros_e_ordem_de_v0():
    def registros(base, parte):
        arquivo = base / "release" / f"{parte}.jsonl"
        return [json.loads(linha) for linha in arquivo.read_text(encoding="utf-8").splitlines()]

    for parte in ("desenvolvimento", "teste"):
        assert registros(BASE_V1, parte) == registros(BASE_V0, parte)


def test_quarentena_v1_nao_compartilha_ids_com_particoes_liberadas():
    quarentena = carregar_release("quarentena")
    liberados = sum((carregar_release(parte) for parte in ("treino", "desenvolvimento", "teste")), [])
    assert len(quarentena) == 29
    assert all(ex.pendencias for ex in quarentena)
    assert {ex.id for ex in quarentena}.isdisjoint(ex.id for ex in liberados)


def test_familias_de_treino_nao_ocorrem_em_avaliacao():
    treino = carregar_release("treino")
    avaliacao = carregar_release("desenvolvimento") + carregar_release("teste")
    assert {ex.familia_id for ex in treino}.isdisjoint(ex.familia_id for ex in avaliacao)


def test_nao_vazamento_perguntas_de_treino_permanecem_distintas_de_dev_e_teste():
    treino = carregar_release("treino")
    dev = carregar_release("desenvolvimento")
    teste = carregar_release("teste")
    assert len(treino) == 107
    assert len(dev) + len(teste) == 25

    reservadas = perguntas_principais(dev) + perguntas_principais(teste)
    reservadas_normalizadas = {normalizar(p) for p in reservadas}

    colisoes: list[tuple[str, str]] = []
    for ex in treino:
        pergunta = normalizar(ex.pergunta)
        assert pergunta not in reservadas_normalizadas, f"pergunta idêntica à de avaliação: {ex.id}"
        for reservada in reservadas:
            if similaridade(pergunta, normalizar(reservada)) >= LIMIAR_SIMILARIDADE_LEVENSHTEIN:
                colisoes.append((ex.id, reservada))
    assert colisoes == [], f"colisões por similaridade treino↔avaliação: {colisoes}"


def test_nao_vazamento_moldes_semanticos_de_treino_nao_reproduzem_de_avaliacao():
    treino = carregar_release("treino")
    dev = carregar_release("desenvolvimento")
    teste = carregar_release("teste")

    moldes_reservados = {molde_semantico(p) for p in perguntas_principais(dev + teste)}

    colisoes = []
    for ex in treino:
        molde = molde_semantico(ex.pergunta)
        if molde in moldes_reservados:
            colisoes.append(ex.id)
    assert colisoes == [], f"moldes semânticos de treino idênticos aos de avaliação: {colisoes}"


def test_nao_vazamento_historicos_de_treino_nao_reproduzem_cenarios_reservados():
    treino = carregar_release("treino")
    dev = carregar_release("desenvolvimento")
    teste = carregar_release("teste")

    reservadas_normalizadas = {normalizar(p) for p in perguntas_principais(dev + teste)}

    vaza: list[tuple[str, str]] = []
    for ex in treino:
        for linha in ex.contexto:
            if normalizar(linha) in reservadas_normalizadas:
                vaza.append((ex.id, linha))
    assert vaza == [], f"perguntas de dev/teste aparecem como histórico em treino: {vaza}"
