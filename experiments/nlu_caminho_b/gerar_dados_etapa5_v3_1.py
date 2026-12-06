"""Gera os dados da Etapa 5 v3.1 (reforço cirúrgico de clarificar e fora_escopo sobre a v3)."""

from __future__ import annotations

from difflib import SequenceMatcher
import json
from pathlib import Path

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU
from experiments.nlu_caminho_b.gerar_dados_etapa5 import (
    DADOS_V7,
    _auditar_disjuncao,
    _carregar_textos_eval,
    _item_1comp,
    _norm,
    _salvar_jsonl_e_manifesto,
)
from experiments.nlu_caminho_b.gerar_dados_etapa5_v3 import (
    _gerar_dev_calibracao_misto,
    _gerar_dev_transferencia_b_v2,
    _gerar_dose_v3,
    _sanear_adicionais_treino_v3,
)
from experiments.nlu_caminho_b.preflight_dados import verificar_dados, verificar_qualidade_estrutural
from experiments.nlu_caminho_b.run_etapa5_colab import (
    _resolver_manifestos_etapa5,
    _validar_transferencia,
)

RAIZ = Path(__file__).resolve().parents[2]
SAIDA_V3_1_DIR = Path(__file__).resolve().parent / "dados_etapa5_v3_1"
BENCHMARK_180 = Path(__file__).resolve().parent / "benchmark_180.jsonl"


def _gerar_dose_v3_1() -> list[AnotacaoNLU]:
    """Gera 110 itens 1-comp para fechar clarificar (65) e fora_escopo informativo (45)."""
    itens: list[AnotacaoNLU] = []
    idx = 0

    agravos = [
        "rubéola",
        "tétano",
        "caxumba",
        "difteria",
        "botulismo",
        "raiva humana",
        "febre maculosa",
        "doença de Chagas",
        "malária",
        "hanseníase",
        "tuberculose",
        "leishmaniose",
        "sarampo",
        "cólera",
        "febre tifoide",
        "esporotricose",
        "oncocercose",
        "peste bubônica",
        "febre recorrente",
        "psitacose",
        "actinomicose",
        "nocardiose",
        "histoplasmose",
        "paracoccidioidomicose",
        "giardíase",
    ]

    # 25 clarificar com período relativo sem ano explícito
    rel_tpls = [
        "Preciso saber quantos casos de {a} surgiram neste ano.",
        "Qual foi o volume de atendimentos por {a} durante o mês passado?",
        "Mostre o levantamento de ocorrências de {a} referentes ao ano passado.",
        "Quantos atendimentos de {a} houve nos últimos meses?",
        "Informe o total de internações por {a} neste semestre.",
        "Preciso dos casos de {a} para este ano ou o anterior.",
        "Quantas ocorrências de {a} foram registradas no trimestre passado?",
        "Me passa os números de {a} na semana passada.",
        "Quero consultar as notificações de {a} neste mês.",
    ]
    for i in range(25):
        a = agravos[i % len(agravos)]
        tpl = rel_tpls[(i + (i // len(rel_tpls))) % len(rel_tpls)]
        itens.append(_item_1comp(f"cb_trn31_{idx:04d}", "trn31_clar_relativo", tpl.format(a=a), "clarificar"))
        idx += 1

    # 25 clarificar com substantivos analíticos fortes de painel/boletim sem recorte obrigatório
    incomp_tpls = [
        "Quantos registros de {a} aparecem hoje no painel?",
        "Qual o total de fichas de {a} no painel?",
        "Quantos boletins epidemiológicos ativos de {a} existem?",
        "Quantos registros de {a} estão ativos no sistema?",
        "Quantos alertas ativos de {a} aparecem agora?",
        "Me mostra os registros ativos de {a}.",
        "Quero o quantitativo de {a} sem indicar o período.",
        "Informe quantos boletins de {a} seguem abertos no painel.",
    ]
    for i in range(25):
        a = agravos[(i + 5) % len(agravos)]
        tpl = incomp_tpls[(i + (i // len(incomp_tpls))) % len(incomp_tpls)]
        itens.append(_item_1comp(f"cb_trn31_{idx:04d}", "trn31_clar_incompleto", tpl.format(a=a), "clarificar"))
        idx += 1

    # 15 clarificar telegráficos curtos (2-3 palavras, sem ano/UF)
    tel_tpls = [
        "registros {a}",
        "fichas {a}",
        "notificacoes {a}",
        "boletins {a}",
        "total casos {a}",
    ]
    for i in range(15):
        a = agravos[(i + 10) % len(agravos)]
        tpl = tel_tpls[i % len(tel_tpls)]
        itens.append(_item_1comp(f"cb_trn31_{idx:04d}", "trn31_clar_telegrafico", tpl.format(a=a), "clarificar"))
        idx += 1

    # 45 fora_escopo informativos/explicativos/definitórios/cotações (sem tópicos do dev_b_v2)
    fe_informativos = [
        "Explique as regras de cálculo do décimo terceiro salário na CLT.",
        "Qual é a fórmula química do hidróxido de sódio e sua massa molar?",
        "Descreva o funcionamento do protocolo TCP/IP em redes locais.",
        "Como calcular o imposto de renda retido na fonte sobre aluguel?",
        "Qual a cotação atual do iene japonês em relação ao dólar?",
        "O que diz a legislação sobre aviso prévio indenizado?",
        "Defina o conceito de entropia na termodinâmica clássica.",
        "Quais são as etapas de refino do petróleo bruto?",
        "Explique as regras de amortização pela tabela SAC em financiamentos.",
        "Qual é a fórmula da velocidade média no movimento retilíneo uniforme?",
        "Descreva o funcionamento de um motor elétrico de indução trifásico.",
        "Como calcular a área de um trapézio isósceles?",
        "Qual a cotação atual da libra esterlina em reais?",
        "O que diz o Código de Defesa do Consumidor sobre direito de arrependimento?",
        "Defina o conceito de polimorfismo na programação orientada a objetos.",
        "Quais são as etapas da fotossíntese nas plantas vasculares?",
        "Explique as regras de pontuação no tênis de mesa oficial.",
        "Qual é a fórmula química do carbonato de cálcio?",
        "Descreva o funcionamento de um banco de dados relacional com índices B-tree.",
        "Como calcular juros compostos em aplicações mensais?",
        "Qual a cotação atual do ouro por grama no mercado internacional?",
        "O que diz a Constituição sobre o prazo de mandato dos senadores?",
        "Defina o conceito de inflação de demanda na macroeconomia.",
        "Quais são as etapas de produção do aço em alto-forno?",
        "Explique as regras de impedimento no futebol de campo.",
        "Qual é a fórmula da energia cinética relativística?",
        "Descreva o funcionamento da criptografia assimétrica RSA.",
        "Como calcular a distância focal de uma lente convergente?",
        "Qual a cotação atual do franco suíço frente ao euro?",
        "O que diz a lei trabalhista sobre adicional de periculosidade?",
        "Defina o conceito de tectônica de placas na geologia.",
        "Quais são as etapas da fermentação alcoólica na panificação?",
        "Explique as regras de usucapião urbano no Código Civil.",
        "Qual é a fórmula química do etanol e seu ponto de fusão?",
        "Descreva o funcionamento de um compilador de linguagem C.",
        "Como calcular a margem de lucro líquido de uma empresa?",
        "Qual a cotação atual do barril de petróleo Brent?",
        "O que diz o estatuto sobre férias proporcionais no serviço público?",
        "Defina o conceito de efeito Doppler na acústica.",
        "Quais são as etapas de tratamento de esgoto por lodo ativado?",
        "Explique as regras de declaração do ITR para propriedades rurais.",
        "Qual é a fórmula do teorema de Pitágoras em triângulos retângulos?",
        "Descreva o funcionamento de um painel solar fotovoltaico.",
        "Como calcular o coeficiente de variação de uma amostra numérica?",
        "Qual a cotação atual do bitcoin em dólares americanos?",
    ]
    assert len(fe_informativos) == 45
    for q in fe_informativos:
        itens.append(_item_1comp(f"cb_trn31_{idx:04d}", "trn31_fe_informativo", q, "fora_escopo"))
        idx += 1

    assert len(itens) == 110, f"esperado 110 na dose_v3_1, obtido {len(itens)}"
    return itens


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forcar", action="store_true", help="Permite sobrescrever artefatos existentes.")
    args = parser.parse_args([] if argv is None else argv)

    SAIDA_V3_1_DIR.mkdir(parents=True, exist_ok=True)
    saidas = (
        "treino_caminho_b.jsonl", "manifesto_treino_cb.json",
        "treino_controle.jsonl", "manifesto_treino_controle.json",
        "dev_epoca.jsonl", "manifesto_dev_epoca.json",
        "dev_calibracao.jsonl", "manifesto_dev_calibracao.json",
        "dev_transferencia_b.jsonl", "manifesto_dev_transferencia_b.json",
    )
    if not args.forcar:
        for nome in saidas:
            if (SAIDA_V3_1_DIR / nome).exists():
                raise FileExistsError(f"Saída já existe; preservar artefato: {SAIDA_V3_1_DIR / nome}")

    def _ler_v7(nome: str) -> list[AnotacaoNLU]:
        return [
            AnotacaoNLU.model_validate(json.loads(ln))
            for ln in (DADOS_V7 / nome).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    base_treino = _ler_v7("treino.jsonl")
    dev_epoca = _ler_v7("desenvolvimento.jsonl")
    dev_cal_v7 = _ler_v7("dev_calibracao.jsonl")

    adicionais_v3 = _sanear_adicionais_treino_v3()
    dose_v3 = _gerar_dose_v3()
    dose_v3_1 = _gerar_dose_v3_1()
    treino_total = base_treino + adicionais_v3 + dose_v3 + dose_v3_1
    dev_cal_misto = _gerar_dev_calibracao_misto(dev_cal_v7)
    dev_b_v2 = _gerar_dev_transferencia_b_v2()

    novos_treino_dicts = [x.model_dump() for x in adicionais_v3 + dose_v3 + dose_v3_1]
    dev_b_v2_dicts = [x.model_dump() for x in dev_b_v2]

    erros_trn = verificar_qualidade_estrutural(novos_treino_dicts, dev_b_v2_dicts, min_arestas_dev=25)
    if erros_trn:
        raise RuntimeError(f"Falha estrutural em treino_novo/dev_b_v2: {erros_trn}")
    erros_preflight = verificar_dados([x.model_dump() for x in treino_total], dev_b_v2_dicts, estrito=False, tamanho_dev_esperado=200)
    if erros_preflight:
        raise RuntimeError(f"Falha em preflight básico: {erros_preflight}")

    # Zero duplicatas exatas nas adições/doses
    textos_novos = [_norm(x.entrada.pergunta) for x in adicionais_v3 + dose_v3 + dose_v3_1]
    if len(textos_novos) != len(set(textos_novos)):
        raise RuntimeError("Duplicatas exatas encontradas entre adicionais_v3 + dose_v3 + dose_v3_1")

    # Disjunção contra todos os splits de avaliação
    refs = _carregar_textos_eval()
    refs["dev_cal_misto"] = {_norm(x.entrada.pergunta) for x in dev_cal_misto}

    colisoes = _auditar_disjuncao(treino_total, dev_b_v2, refs)
    legado_dev_b = RAIZ / "experiments/nlu_caminho_b/dados_etapa5/dev_transferencia_b.jsonl"
    if legado_dev_b.is_file():
        legado_norm = {_norm(json.loads(ln)["entrada"]["pergunta"]) for ln in legado_dev_b.read_text(encoding="utf-8").splitlines() if ln.strip()}
        colisoes["treino_vs_dev_b_legado_exato"] = len({_norm(a.entrada.pergunta) for a in treino_total} & legado_norm)

    dev_norm = {_norm(a.entrada.pergunta) for a in dev_b_v2}
    bench_norm = {_norm(json.loads(ln)["pergunta"]) for ln in BENCHMARK_180.read_text(encoding="utf-8").splitlines() if ln.strip()} if BENCHMARK_180.is_file() else set()
    sim_dev = 0
    for item_v3 in dose_v3 + dose_v3_1:
        q_v3 = _norm(item_v3.entrada.pergunta)
        for q_dev in dev_norm:
            if SequenceMatcher(None, q_v3, q_dev).ratio() >= 0.85:
                sim_dev += 1
    sim_bench = 0
    for item_v31 in dose_v3_1:
        q_v31 = _norm(item_v31.entrada.pergunta)
        for q_b in bench_norm:
            if SequenceMatcher(None, q_v31, q_b).ratio() >= 0.85:
                sim_bench += 1
    colisoes["treino_dose_vs_dev_b_v2_sim85"] = sim_dev
    colisoes["treino_dose_v3_1_vs_benchmark180_sim85"] = sim_bench
    if any(v > 0 for v in colisoes.values()):
        raise RuntimeError(f"Colisões detectadas na auditoria de disjunção: {colisoes}")

    sha_trn = _salvar_jsonl_e_manifesto(
        treino_total,
        SAIDA_V3_1_DIR / "treino_caminho_b.jsonl",
        SAIDA_V3_1_DIR / "manifesto_treino_cb.json",
        "treino",
    )
    sha_ctrl = _salvar_jsonl_e_manifesto(
        base_treino,
        SAIDA_V3_1_DIR / "treino_controle.jsonl",
        SAIDA_V3_1_DIR / "manifesto_treino_controle.json",
        "treino",
    )
    sha_dev_ep = _salvar_jsonl_e_manifesto(
        dev_epoca,
        SAIDA_V3_1_DIR / "dev_epoca.jsonl",
        SAIDA_V3_1_DIR / "manifesto_dev_epoca.json",
        "desenvolvimento",
    )
    sha_dev_cal = _salvar_jsonl_e_manifesto(
        dev_cal_misto,
        SAIDA_V3_1_DIR / "dev_calibracao.jsonl",
        SAIDA_V3_1_DIR / "manifesto_dev_calibracao.json",
        "desenvolvimento",
    )
    sha_dev = _salvar_jsonl_e_manifesto(
        dev_b_v2,
        SAIDA_V3_1_DIR / "dev_transferencia_b.jsonl",
        SAIDA_V3_1_DIR / "manifesto_dev_transferencia_b.json",
        "desenvolvimento",
    )

    _validar_transferencia(_resolver_manifestos_etapa5(SAIDA_V3_1_DIR))

    resumo = {
        "n_treino_total": len(treino_total),
        "n_treino_adicional": len(adicionais_v3),
        "n_treino_dose_v3": len(dose_v3),
        "n_treino_dose_v3_1": len(dose_v3_1),
        "n_dev_epoca": len(dev_epoca),
        "n_dev_calibracao_misto": len(dev_cal_misto),
        "n_dev_transferencia_b_v2": len(dev_b_v2),
        "sha256_treino": sha_trn,
        "sha256_treino_controle": sha_ctrl,
        "sha256_dev_epoca": sha_dev_ep,
        "sha256_dev_calibracao": sha_dev_cal,
        "sha256_dev_b_v2": sha_dev,
        "colisoes_disjuncao": colisoes,
    }
    print(json.dumps(resumo, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
