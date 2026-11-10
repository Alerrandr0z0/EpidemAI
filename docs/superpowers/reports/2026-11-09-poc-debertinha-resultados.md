# Relatório de Resultados — PoC DeBERTinha com Acumulação Corrigida

> Evidência histórica preservada; não descreve o treino multitarefa ainda pendente. Continuidade em `docs/superpowers/plans/2026-11-10-plano-unico-nlu-kaggle-avaliacao.md`.

Data da execução: 2026-11-09 / 2026-11-10 UTC.
Status do kernel Kaggle: **KernelWorkerStatus.COMPLETE** (versão 3).
Plano de referência histórico: `2026-11-09-poc-debertinha-corrigido.md` (substituído; versão no histórico Git). Continuidade no plano único indicado acima.

---

## 1. Escopo e Limitações Metodológicas

- **Escopo restrito:** classificador discriminativo experimental de 4 decisões (`executar`, `clarificar`, `fora_escopo`, `nao_respondível`), e **não** o decodificador completo de spans, filtros e SQL analítico.
- **Isolamento do teste:** a partição de teste (12 registros) permaneceu lacrada, nunca foi incluída no pacote, lida ou utilizada no ajuste de pesos ou na seleção de checkpoints.
- **Quarentena estrita:** 29 registros retidos em quarentena não foram incluídos.
- **Tamanho e representatividade da partição de desenvolvimento (13 exemplos):**
  - A distribuição de classes em desenvolvimento é 11 `executar`, 1 `clarificar`, 1 `fora_escopo` e 0 `nao_respondível`.
  - Para `nao_respondível`, o suporte é zero (recall indefinido / `null`).
  - Para `clarificar` e `fora_escopo`, cada uma tem exatamente um exemplo; seu recall varia entre 0% e 100% com o acerto ou erro de um único caso.
  - Uma única semente (42) e 13 exemplos de desenvolvimento não demonstram generalização estatística ou segurança clínica.
- **Ressalva de integridade de proveniência do modelo:** o snapshot local utilizado corresponde aos bytes da revisão remota `sagui-nlp/debertinha-ptbr-xsmall` (`f15ef7e1998ba249d1ec5e52a70a59903f984baa`). No entanto, o `config.json` tanto local quanto remoto declara `_name_or_path: "/content/albertinha-ptbr-xsmall"` e `DebertaV2Model`. Trata-se de particularidade do repositório upstream, e a correspondência por SHA-256 atesta igualdade de bytes, não certificação independente.
- **Distinção entre métricas de treino e desenvolvimento:**
  - `loss_treino` é a média das perdas ponderadas (frequência inversa de classes) observadas durante as passagens de treinamento com acumulação.
  - `dev_loss` é a perda média não-ponderada, calculada em modo de avaliação ao final de cada época. Elas não são diretamente comutáveis.

---

## 2. Proveniência e Identidade dos Artefatos

### 2.1 Entradas Utilizadas no Pacote Remoto

Os datasets privados criados no Kaggle (`alerrandr0z0/epidemai-nlu-poc-dados-20261109` v2 e `alerrandr0z0/epidemai-nlu-poc-modelo-20261109` v1) contêm estritamente os seguintes arquivos e hashes:

| Arquivo | Destino Remoto | SHA-256 Observado |
|---|---|---|
| `treino.jsonl` (107 linhas) | `dados-expandidos/treino.jsonl` | `5c9da3e96a861075cf12129651138fd7a5fe0c3bf8f4cf0d2e6e357c5d7387db` |
| `desenvolvimento.jsonl` (13 linhas) | `dados-expandidos/desenvolvimento.jsonl` | `83bb12f69729062a57a42ae064cb780b2e87e63bff5f2df6723fc4110716036f` |
| `__init__.py` | `dados-expandidos/codigo/experiments/dataset_analitico/__init__.py` | `c6c1284e185a3b3d9685a876b595387c93ae10b41bb61216d9dbe27346d150bb` |
| `treinar_cli.py` | `dados-expandidos/codigo/experiments/dataset_analitico/treinar_cli.py` | `9ce4836f7a3329ec7c4f6ae328b93343fde8968d401146206b3f4b22a7e44537` |
| `treino_debertinha.py` | `dados-expandidos/codigo/experiments/dataset_analitico/treino_debertinha.py` | `d42684792e9042a3f7d42c71eb5ecddbaef95bdd3ce09ac0b2b0af52cae92559` |
| `model.safetensors` | `modelo/model.safetensors` | `f9dfb9c0706ff56d203f7ffd40635fc72b7e572fc385144afbdb8446e7345d4f` |
| `config.json` | `modelo/config.json` | `42e25498ca15f56089364ed9587e4148ba2cda2df5b60020c8522d0507e9f49d` |
| `tokenizer.json` | `modelo/tokenizer.json` | `ed180f9ed503fd006a32e079d2bdacec92fcd4ba51899b3fdcb52f1163decf32` |
| `tokenizer_config.json` | `modelo/tokenizer_config.json` | `856c0b28c369e8aaff471148b2eae515cac73bc19d35867336088be873983b2d` |
| `special_tokens_map.json` | `modelo/special_tokens_map.json` | `311de3f4eed9d76a43bf0d71f10e62e086ca65ccce9f15d5da0d2098bf519ecc` |

### 2.2 Artefatos Produzidos e Baixados

Diretório local preservado: `/home/alerrandro/opencode-auditoria-nlu/execucao-poc-2026-11-09-v3/`

| Arquivo Baixado | Tamanho (bytes) | SHA-256 |
|---|---|---|
| `resultado_enunciado/metricas.json` | 11.188 | `c3f5fcaf65cbae70257b8e7d887d49e37e328ea28cc06f95b8f4ac61a8e111c8` |
| `resultado_enunciado/melhor.pt` | 489.815.120 | `5080f127ba671019ec878856dc3689446ff936408bff83d94b0ff89cfbc5ae3d` |
| `resultado_enunciado/ultimo.pt` | 489.815.120 | `772d9a18b591d29c7b6753881ac2f0527719536b7f9fd021ae101ac6c8916997` |
| `resultado_enunciado/melhor_modelo.pt` | 163.270.659 | `0246e2317c8bc7284e17998d9c0f15c099ac036c7f9b9456e6b558cc1db26885` |
| `resumo_enunciado.json` | 9.154 | `a2f22fadcb6914f84b7b67ff9eba8b7ed35105b84af3b3534a6673c5c7b1ef16` |
| `epidemai-nlu-poc-debertinha-20261109.log` | 53.217 | `2ddcb9478bcb1f3a38d724b00a842e8c5397e90c7c8d76912d8feee412dccbd6` |

*Nota de integridade interna:* Os tensores de modelo contidos em `melhor.pt`, `ultimo.pt` e `melhor_modelo.pt` foram comparados chave a chave em CPU local e são rigorosamente idênticos (200 tensores), confirmando que a época 10 foi a melhor e a última da rodada.

---

## 3. Ambiente e Hardware de Execução

- **Acelerador:** GPU Tesla T4 (Kaggle Dedicated Worker).
- **Driver / CUDA:** PyTorch `2.11.0+cu130`.
- **Bibliotecas:** `transformers==5.20.2`, `accelerate==1.15.0`, `numpy==2.1.3`, Python `3.13.16`.
- **Duração do treino:** 111,00 segundos (~1 min 51 s).
- **Pico de memória GPU alocada:** 835.928.064 bytes (~797,2 MB).
- **Acesso à rede:** desativado (`enable_internet=False`).

---

## 4. Configuração Experimental

- **Modo de entrada:** `enunciado` (formato `"Pergunta: ..."` ou `"Histórico: ... | Pergunta: ..."` sem prompt de política).
- **Semente de reprodutibilidade:** 42.
- **Épocas:** 10.
- **Tamanho do batch:** 1 exemplo por passo de forward.
- **Passos de acumulação de gradientes:** 8 (com correção de normalização pelo tamanho efetivo do resíduo de 3 exemplos no passo 14).
- **Otimizador:** AdamW.
- **Taxas de aprendizado discriminativas:** `lr_encoder=2e-5`, `lr_cabeca=5e-4`.
- **Limite de tokens:** 512 tokens (sem truncamento observado nos exemplos de v1).
- **Dropout:** 0,1 antes da cabeça linear.
- **Pesos de classe balanceados no treino:**
  - `executar`: 0,60795
  - `clarificar`: 0,89167
  - `fora_escopo`: 2,05769
  - `nao_respondível`: 1,33750

---

## 5. Histórico de Treinamento por Época

| Época | Loss Treino (Ponderada) | Acurácia Treino | Loss Dev (Não-ponderada) | Acurácia Dev | Matriz Dev `[ex, cl, fe, nr]` |
|:---:|:---:|:---:|:---:|:---:|:---|
| 1 | 1,4495 | 41,12% (44/107) | 1,4182 | 7,69% (1/13) | `[[0, 1, 5, 5], [0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]` |
| 2 | 1,3787 | 48,60% (52/107) | 1,4048 | 15,38% (2/13) | `[[1, 8, 2, 0], [0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]` |
| 3 | 1,3374 | 74,77% (80/107) | 1,3126 | 69,23% (9/13) | `[[8, 2, 0, 1], [0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]` |
| 4 | 1,3395 | 71,03% (76/107) | 1,3152 | 38,46% (5/13) | `[[4, 3, 1, 3], [0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]` |
| 5 | 1,2136 | 69,16% (74/107) | 1,3039 | 30,77% (4/13) | `[[2, 1, 3, 5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]` |
| 6 | 1,0536 | 73,83% (79/107) | 1,2719 | 23,08% (3/13) | `[[2, 1, 5, 3], [0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]` |
| 7 | 0,8057 | 80,37% (86/107) | 1,1665 | 46,15% (6/13) | `[[5, 0, 0, 6], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]]` |
| 8 | 0,4949 | 89,72% (96/107) | 0,7661 | 69,23% (9/13) | `[[8, 0, 0, 3], [0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]]` |
| 9 | 0,3967 | 91,59% (98/107) | 1,0328 | 53,85% (7/13) | `[[6, 0, 0, 5], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]]` |
| **10** | **0,2283** | **94,39% (101/107)** | **0,4984** | **84,62% (11/13)** | `[[10, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]]` |

*Critério de seleção:* O checkpoint salvo como `melhor.pt` corresponde rigorosamente à época de menor `dev_loss`, que foi a **Época 10** (`0,4984`).

---

## 6. Avaliação Detalhada no Melhor Checkpoint (Época 10)

### 6.1 Matriz de Confusão no Treino (107 exemplos)

Ordem dos índices e classes:
0: `executar` | 1: `clarificar` | 2: `fora_escopo` | 3: `nao_respondível`

```
Real \ Predito      executar  clarificar  fora_escopo  nao_respondível
executar                43          1            0                0
clarificar               5         25            0                0
fora_escopo              0          0           13                0
nao_respondível          0          0            0               20
```

- Acurácia de treino: 101 / 107 (94,39%).
- Erros de treino:
  - 1 exemplo de `executar` classificado como `clarificar`.
  - 5 exemplos de `clarificar` classificados como `executar`.
  - `fora_escopo` (13/13) e `nao_respondível` (20/20) obtiveram 100% de precisão e recall dentro do conjunto de treino.

### 6.2 Matriz de Confusão no Desenvolvimento (13 exemplos)

```
Real \ Predito      executar  clarificar  fora_escopo  nao_respondível
executar                10          0            1                0
clarificar               0          1            0                0
fora_escopo              1          0            0                0
nao_respondível          0          0            0                0
```

- Acurácia de desenvolvimento: 11 / 13 (84,62%).
- Métricas por classe:

| Decisão | Suporte | Acertos | Preditos | Recall | Precisão | F1-Score |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `executar` | 11 | 10 | 11 | 0,9091 (10/11) | 0,9091 (10/11) | 0,9091 |
| `clarificar` | 1 | 1 | 1 | 1,0000 (1/1) | 1,0000 (1/1) | 1,0000 |
| `fora_escopo` | 1 | 0 | 1 | 0,0000 (0/1) | 0,0000 (0/1) | 0,0000 |
| `nao_respondível` | 0 | 0 | 0 | **null** (sem suporte) | **null** (sem predições) | **null** |

- Detalhamento dos erros em desenvolvimento:
  - 1 exemplo real de `executar` foi predito como `fora_escopo`.
  - 1 exemplo real de `fora_escopo` foi predito como `executar`.
  - O exemplo real de `clarificar` foi corretamente predito como `clarificar`.

---

## 7. Comparativo com o Histórico Exploratório Anterior (v7)

A rodada v7 anterior havia sido executada com o código preliminar (onde o resíduo incompleto de gradientes era dividido pelo fator estático 8, e o resumo falhava por import ausente de `json`).

| Métrica / Parâmetro | Histórico v7 (Exploratório) | PoC Atual (v3 corrigida) |
|---|---|---|
| Acumulação de gradientes | 8 (resíduo final incompleto / 8) | 8 (resíduo final normalizado por 3) |
| Import do código no kernel | Variável sem conferência de `__init__.py` | SHA-256 verificado para 3 módulos |
| Verificação de modelo no kernel | Busca recursiva não-fixada | Diretório isolado + 5 hashes SHA-256 |
| Status final do kernel | ERROR (falha de `json` no resumo) | **COMPLETE** |
| Duração de execução GPU | 131,84 s | 111,00 s |
| Pico de memória GPU | ~797,2 MB | ~797,2 MB |
| Época selecionada | 10 | 10 |
| Loss treino na época 10 | 0,2489 | 0,2283 |
| Acurácia treino na época 10 | 91,59% (98/107) | 94,39% (101/107) |
| Dev Loss na época 10 | 0,3874 | 0,4984 |
| Dev Acurácia na época 10 | 92,31% (12/13) | 84,62% (11/13) |
| Matriz Dev na época 10 | `[[11, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]]` | `[[10, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]]` |

**Nota técnica metodológica:** Esta comparação é estritamente documental e exploratória. **Não é metodologicamente válido atribuir causalidade a uma única alteração de código** (como a normalização dos gradientes residuais) para explicar a diferença na perda ou na acurácia de desenvolvimento, pois a partição de desenvolvimento possui apenas 13 exemplos (onde um único exemplo altera a acurácia em 7,7 pontos percentuais) e as execuções em GPU em float32 possuem dispersões estocásticas de paralelismo de redução de tensores em hardware.

---

## 8. Incidentes e Diagnóstico Durante a Execução Remota

Durante o envio da Task 3 no Kaggle, ocorreram dois eventos operacionais que foram diagnosticados e solucionados antes da execução bem-sucedida:

1. **Estrutura de diretório no upload do Kaggle CLI:**
   - Na versão 1 do dataset de dados, o comando `kaggle datasets create` empacotou o conteúdo sem o nível superior `dados-expandidos/`. O preflight do notebook procurava o padrão `*dados-expandidos*` e falharia.
   - *Correção:* Criou-se a versão 2 com o encapsulamento `empacotamento/dados-expandidos/`, garantindo a estrutura esperada no ambiente montado.
2. **Caminho de montagem de Datasets Privados no Kaggle:**
   - Na versão 1 do kernel, a execução falhou em ~35 segundos com `FileNotFoundError: /kaggle/input/epidemai-nlu-poc-modelo-20261109`.
   - *Diagnóstico imediato (sem gastar nova GPU):* Foi despachado um kernel de diagnóstico em CPU (versão 2) que inspecionou `/kaggle/input`. Ele revelou que neste ambiente os datasets são montados sob `/kaggle/input/datasets/<owner>/<slug>/`.
   - *Correção:* A configuração no notebook foi atualizada para `/kaggle/input/datasets/alerrandr0z0/epidemai-nlu-poc-modelo-20261109`. A versão 3 do kernel foi submetida com GPU T4 e completou perfeitamente.

---

## 9. Decisão Metodológica e Próximos Passos

1. **A PoC discriminativa está concluída e reproduzível:**
   - O pipeline com modo `enunciado`, acumulação com normalização correta do resíduo e taxas discriminativas provou-se estável, executável em < 2 minutos em GPU T4 e com preflight estrito que bloqueia código ou dados não conferidos.
2. **Limitações que impedem congelamento como modelo final de produção:**
   - O conjunto de desenvolvimento atual (13 exemplos) é estatisticamente frágil para guiar decisões de arquitetura e hiperparâmetros (especialmente devido à ausência de `nao_respondível` e ao suporte unitário de `clarificar` e `fora_escopo`).
   - O teste lacrado (12 exemplos) deve continuar estritamente protegido.
3. **Decisão:**
   - **Não** avaliar o conjunto de teste agora.
   - Prosseguir para a estruturação do pipeline de decodificação completa (extração estruturada / geração de spans de filtros epidemiológicos) ou para a expansão cuidadosa das partições de validação antes de qualquer benchmark definitivo.
