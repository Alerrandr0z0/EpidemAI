# NLU unificado — uso experimental

**Execução e histórico:** `docs/superpowers/plans/2026-11-10-plano-unico-nlu-kaggle-avaliacao.md`. Este documento explica os contratos/interfaces experimentais; as seções técnicas abaixo preservam os requisitos da infraestrutura inicial e os resultados efetivamente executados em v1 (2026-11-14) estão registrados na seção final e nos relatórios datados.

O experimento decompõe pedidos contíguos, classifica quatro decisões e prevê dependências com um encoder DeBERTinha compartilhado. Não gera SQL, não autoriza consultas e não integra a API de produção.

## Entrada e contratos

`EntradaNLU(pergunta, historico)` preserva o texto original. `AnotacaoNLU` versão `1.0.0` registra família, componentes, offsets Python e dependências ou esclarecimento global exclusivo. Não é migração de `Exemplo` 0.2.0.

Fluxo de inferência:

```python
from experiments.dataset_analitico.contrato_nlu_unificado import EntradaNLU
from experiments.dataset_analitico.decodificacao_nlu import LimiaresNLU, para_pedido_misto
from experiments.dataset_analitico.inferencia_nlu import prever_entrada
from experiments.dataset_analitico.resolucao_mista import resolver_pedido

# modelo e tokenizer devem corresponder ao checkpoint/configuração congelados.
# Nota: o exemplo mínimo mostra 2048; a receita congelada de v1 usou orcamento_tokens=4096.
previsao = prever_entrada(
    modelo, EntradaNLU(pergunta=texto, historico=[]), tokenizer,
    limite=512, orcamento_tokens=4096, limiares=limiares_congelados,
)
pedido = para_pedido_misto(previsao)
itens = resolver_pedido(pedido, resultados={})  # não executa consultas
```

Excesso de entrada, BIO inválido, baixa confiança, NaN ou ciclo levam a esclarecimento. Histórico não fornece componentes, apenas contexto. Componentes atravessam blocos sem perda de tokens, mas o encoder não ganha atenção entre blocos.

Offsets no mapa compartilhado de treino e decodificação excluem espaços nas bordas de tokens que também contêm texto; os IDs de tokens e a entrada original não são alterados. Tokens inteiramente de espaço não são descartados. Um span anotado que inclua espaço externo pode continuar não representável e deve ser sinalizado, não corrigido silenciosamente.

## Preflight de treino (sem carregar pesos)

Novos arquivos JSONL contêm `AnotacaoNLU`, não exports históricos. Cada manifesto tem `versao` e `arquivos`; cada entrada declara `papel`, caminho relativo, SHA-256, IDs e famílias. Manifestos de treino/dev contêm somente seu próprio papel. Metadados são comparados com o conteúdo, não apenas confiados.

Configuração mínima:

```json
{
  "modelo": "sagui-nlp/debertinha-ptbr-xsmall",
  "revisao": "f15ef7e1998ba249d1ec5e52a70a59903f984baa",
  "epocas": 5,
  "taxa": 0.0001,
  "acumulacao": 1,
  "limite": 512,
  "orcamento_tokens": 4096,
  "semente": 42,
  "candidatos_limiares": [
    {"bio": 0.5, "decisao": 0.5, "dependencia": 0.5, "margem_dependencia": 0.1}
  ]
}
```

O exemplo documenta uma receita, não autorização ou recomendação de qualidade. Ajustes devem ficar restritos ao novo desenvolvimento. Antes de usar corpus, registrar/revisar rótulos, gerador, distribuição, fontes e proveniência; preflight de integridade não certifica esses itens.

```bash
uv run python -m experiments.dataset_analitico.treinar_nlu_cli \
  --base CAMINHO_EXPERIMENTO \
  --manifesto-treino MANIFESTO_TREINO --sha256-manifesto-treino HASH_CONFIAVEL_TREINO \
  --manifesto-dev MANIFESTO_DEV --sha256-manifesto-dev HASH_CONFIAVEL_DEV \
  --config CONFIG_JSON --saida DIRETORIO_NOVO --preflight
```

Obter os hashes esperados de um registro confiável anterior, não recalculá-los para aceitar corrupção. A saída deve estar vazia ou não existir. O CLI executável só treina sem `--preflight` e com `--autorizacao-treino SIM`; GPU exige ainda `--autoriza-gpu`. (Na entrega inicial de infraestrutura nenhuma execução havia sido autorizada; as execuções efetivas de `v1` em 2026-11-14 ocorreram pela ponte offline em CPU e posteriormente no Kaggle em `NvidiaTeslaT4`, registradas ao final.)

### Ponte offline do pacote Kaggle — protótipo local

`preparar_pacote_nlu` empacota caminhos explícitos de treino/dev e modelo; `kaggle_unificado.ipynb` exige `NLU_PACOTE` e `NLU_INVENTARIO_SHA256` obtido de registro confiável externo. Antes de importar a ponte do pacote, o notebook confere inventário e arquivos. A ponte copia os mesmos bytes conferidos para um diretório de trabalho novo, marca os arquivos copiados como somente leitura e cria uma configuração derivada apontando para a cópia local do modelo; código, dados e manifestos usados pelo comando também vêm da cópia. Ela registra hashes da configuração original/derivada, inventário, tokenizer e `safetensors`, e prepara ambiente `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`. O notebook **executa apenas preflight**; `preparar_execucao_offline` não executa comandos. Ela só devolve um comando de treino quando recebe autorização explícita para treino e GPU, mas isso não constitui autorização para enviá-lo ou executá-lo.

Os testes usam arquivos de modelo fictícios: verificam a ponte de argumentos e a detecção de adulteração, não o carregamento do DeBERTinha real. Um inventário local não autentica origem dos pesos, versão do tokenizer ou custódia; permissões somente de leitura tampouco impedem alteração por processos com privilégios ou pelo próprio proprietário. A implementação mantém os bytes verificados em memória antes de copiá-los, portanto seu custo de memória e espaço ainda deve ser medido com o pacote real. Antes de treinar é necessário demonstrar isolamento/imutabilidade adequados, revisão/modelo offline corretos, mounts e dependências reais, além de registrar autorização e orçamento. O notebook atual não substitui essa integração.

Treino usa supervisão ouro; validação faz inferência em duas passagens sem spans ouro. Melhor época minimiza a loss substituta de desenvolvimento descrita no protocolo. Após restaurar essa época, calibram-se os limiares na grade registrada, priorizando menor execução indevida, cadeia estrutural exata e cobertura.

Artefatos: `ultimo.pt`, `melhor.pt` e `metricas.json`. O melhor checkpoint contém encoder/cabeças, otimizador, configuração, hashes, RNG, versões e limiares. Checkpoints PyTorch são artefatos confiáveis locais; não carregar pickle de origem desconhecida. Não se promete retomada bit a bit ou determinismo entre hardware/versões.

## Revisão por IA e avaliação

`validar_revisoes(..., modo="ia_exploratoria")` exige identidade/modelo do revisor, leitura cega, decisão IA e digest da anotação completa; retorna `exploratorios`. IDs duplicados são recusados; famílias repetidas são recusadas na amostra primária, mas podem ter variantes na mesma partição do corpus. Desacordo IA exige `resolucao`, `modelo_adjudicador` e três identificadores distintos em `contexto_autor`, `contexto_revisor`, `contexto_adjudicador`, além do terceiro responsável. Não retorna aprovação humana para revisão IA. Esses campos são evidências registradas, não prova automática de independência/correção. Não inventar sessões ou revisões.

No modo `finalidade="corpus"`, `tipo_revisor` deve declarar explicitamente `ia` ou `humano`; ausência não vira aprovação humana implícita. Identidades e contextos iguais após remover espaços externos não contam como distintos. O validador de lote também exclui das listas liberadas itens com erro ou fonte pendente. Isso não verifica se identidades e fontes declaradas correspondem a revisão real.

`avaliar_pedidos` associa pares na ordem fornecida e exige a mesma entrada. Spans são associados por fonte/início/fim exatos; IDs dos componentes são locais. Omissões não desaparecem do recall. Cadeia exata nessa função é **estrutural**, não qualidade de texto final.

`avaliar_indices` separa o primeiro componente em ordem textual da cadeia: uma dependência omitida pode acertar o primário e errar a cadeia. Predição `None` representa falha técnica e permanece no denominador; um esclarecimento global sem índice fica somente na análise secundária. `avaliar_indices_estratificados` liga esses registros à amostra finita estratificada, exigindo as famílias efetivamente sorteadas e sua classe pré-registrada. Sozinhas, essas interfaces puras de métrica não autenticam modelo ou custódia, não validam semanticamente rótulos e não autorizam inferência sobre usuários reais; para `v1`, o catálogo confirmatório e o protocolo `1.2.0` foram congelados em 2026-11-14 (`resultado_avaliacao_confirmatoria.json`).

`avaliar_nlu_cli.verificar_congelamento` exige hash externo do protocolo e verifica limiares, configuração, tokenizer, código e bytes do checkpoint antes de ler o manifesto. A versão de protocolo `1.1.0` exige adicionalmente `modelo_config`, `tokenizer_config` e `special_tokens_map`, além do `tokenizer` principal; `1.0.0` permanece somente para compatibilidade de fixtures e é identificado como snapshot incompleto. Devolve os bytes verificados em `_snapshots`, sem desserializar pesos. O módulo `avaliar_nlu_cli.py` integra também `criar_preditor_checkpoint` (que carrega o snapshot offline real do DeBERTinha e o checkpoint congelado `melhor.pt`) e foi utilizado na execução confirmatória única de `v1` em 2026-11-14 via custodiante segregado (`protocolo_avaliacao_confirmatoria.json`, `v1.2.0`), gerando `resultado_avaliacao_confirmatoria.json`; por si só, hashes de entrada não substituem o registro de custódia nem auditoria humana.

`avaliar_fixtures_congelado` integra esse preflight ao matching usando um preditor injetado: lê e reconfere dados após o congelamento, rejeita metadados ou famílias primárias duplicadas antes da inferência e fornece ao preditor apenas entrada, limiares e snapshots de modelo, sem gabarito ou manifesto. Falhas de predição permanecem no denominador. Quando chamada em testes unitários com preditor mockado, não prova correspondência com pesos reais; na execução confirmatória de `v1`, foi alimentada pelo preditor offline verificado de `criar_preditor_checkpoint` sob custódia segregada.

O protocolo `1.2.0` acrescenta o catálogo congelado com hash canônico e o desenho com plano, semente e IDs secundários (`estratificado_srs_sem_reposicao`, `hoeffding_serfling_bonferroni`). Antes de chamar o preditor, exige que famílias e classes primárias correspondam exatamente ao sorteio e que os esclarecimentos globais correspondam aos IDs secundários pré-declarados. Catálogo, manifesto e desenho não são entregues ao preditor. Esse esquema foi congelado e executado uma única vez para `v1` em `protocolo_avaliacao_confirmatoria.json`; um intervalo matemático finito (`meia_largura = 0,0` por censo do catálogo) **não comprova** que o catálogo represente perguntas abertas de usuários reais nem atesta bom desempenho empírico.

`avaliar_apresentacao` compara estado/conteúdo integral com o resolvedor e os resultados autorizados da fixture. Detecta acréscimos de prosa, recusas ausentes e bloqueios ignorados; não verifica a veracidade dos resultados externos.

`relatorio_recall_independente` aceita somente uma unidade por família e peso 1. Sem `desenho`, não há intervalos. Para referência matemática IID com n fixo:

```python
desenho = {
    "tipo": "iid_familias_n_fixo", "n_planejado": 6000,
    "indice_predefinido": True, "rotulacao": "ia_exploratoria",
}
```

Na operação real, `n_planejado` vem do pré-registro, **nunca** é ajustado para coincidir com os resultados observados. O exemplo só mostra a forma da API. Metadados não comprovam independência ou correção dos rótulos. Wilson/Bonferroni é nominal aproximado; 618 observações de cada classe é referência de precisão, não garantia de suporte ou de cobertura exata. Sem população G definida não há inferência populacional; rótulos IA medem concordância com referência IA, não adjudicação especializada.

## Fora da entrega

Gerador de corpus G para milhares de famílias, adjudicação clínica humana, SQL e integração de produção. Reservas históricas ficam intocadas.

## Execução Experimental Concluída (2026-11-14)

- **Pesos e configuração congelados (14 épocas offline via `ponte_kaggle_nlu.preparar_execucao_offline` + validação GPU Kaggle posterior):**
  - Checkpoint CPU selecionado na avaliação confirmatória (`melhor_epoca = 10` de `14`, `380,13 s`): `/home/alerrandro/opencode-auditoria-nlu/treino_nlu_v1/nlu-treino-v1/artefatos/melhor.pt` (SHA-256 `be9bf0fd023f5607c7dde56f4ef57b8e0d56946fbc03e1afb6c3b21da42cf107`).
  - Execução GPU Kaggle resolvida via `notebook` privado (`alerrandr0z0/nlu-unificado-treino-v1-gpu-20261114`, `2x Tesla T4`, `165,27 s`, `KernelWorkerStatus.COMPLETE`, `melhor_epoca = 11`): `/home/alerrandro/opencode-auditoria-nlu/treino_nlu_v1_gpu/nlu-treino-v1/artefatos/melhor.pt` (SHA-256 `093aa2a83a3d473ce887f4cb6426be3d28c58875ca1966d4c7a1e325353eca9d`), limiares calibrados em dev `{"bio": 0.5, "decisao": 0.5, "dependencia": 0.5, "margem_dependencia": 0.1}` (`spans F1 = 0,4762`, `cadeia_exata = 0,4167`, `cobertura = 0,4583`, `execucoes_indevidas = 1`). Não reavaliado sobre `reserva_confirmatoria_v1` (encerrada após a medição única).
  - Limiares congelados da avaliação confirmatória (`sha256_limiares = b482c49e016c18fdba454026d1f26718e6d0c51b49e5cda88f11b3223432340c`): `{"bio": 0.4, "decisao": 0.4, "dependencia": 0.5, "margem_dependencia": 0.1}` no protocolo [protocolo_avaliacao_confirmatoria.json](file:///home/alerrandro/Projects/EpidemAI/data/dataset_analitico/nlu_unificado/v1/protocolo_avaliacao_confirmatoria.json) (`v1.2.0`, `orcamento_tokens = 4096`).
- **Amostra efetiva:** `52` exemplos de treino, `24` de desenvolvimento e `36` na reserva confirmatória segregada (`32` primários `8/8/8/8` + `4` globais secundários `av-033..av-036`; `21/32` abstenções primárias e `23/36` cobertura secundária na avaliação).
- **Métricas observadas:**
  - **Desenvolvimento (`melhor_epoca = 10`):** `spans F1 = 0,6250`, `arestas F1 = 0,0000`, `cadeia_exata = 0,5000`, `cobertura = 0,6250`. Detalhes em [2026-11-14-nlu-unificado-treino.md](file:///home/alerrandro/Projects/EpidemAI/docs/superpowers/reports/2026-11-14-nlu-unificado-treino.md).
  - **Avaliação confirmatória segregada (`falhas_tecnicas = 0`):** recalls primários em censo finito (`N_d = n_d = 8`) de `executar = 0,0`, `clarificar = 0,125`, `fora_escopo = 0,0`, `nao_respondível = 0,125` (`meia_largura = 0,0` finita, `meta_618_atingida = False`); secundário (`36` pedidos): `spans F1 = 0,3636`, `arestas F1 = 0,0000`, `cadeia_exata = 5/36 = 0,1389`, `cobertura = 23/36 = 0,6389`. Modelo **insuficiente e reprovado para promoção**, documentado em [2026-11-14-nlu-unificado-avaliacao.md](file:///home/alerrandro/Projects/EpidemAI/docs/superpowers/reports/2026-11-14-nlu-unificado-avaliacao.md).
- **Limitações:** `confirmatorio_humano = false` (rótulos/revisão exclusivamente por IA, medindo concordância com referência IA); `meia_largura = 0,0` finita aplica-se apenas ao censo das `32` famílias catalogadas; avaliação confirmatória realizada com o checkpoint CPU (`380,13 s`) após deadlock inicial de fila GPU no Kaggle (posteriormente resolvido via notebook `NvidiaTeslaT4` em `165,27 s`); `reserva_confirmatoria_v1` encerrada sem permissão para novo ajuste, recalibração ou reavaliação com o checkpoint GPU.
