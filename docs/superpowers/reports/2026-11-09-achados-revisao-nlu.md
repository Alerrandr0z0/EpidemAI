# Achados da revisão NLU

> Relatório histórico preservado na consolidação. Não executar checklists/comandos históricos como plano vigente; consultar `docs/superpowers/plans/2026-11-10-plano-unico-nlu-kaggle-avaliacao.md`. As medições abaixo descrevem suas respectivas versões e datas.

## Síntese para o próximo fine-tuning privado

**Escopo:** classificador experimental das quatro decisões, não o decodificador completo de spans e campos estruturados. O teste permanece lacrado para ajuste e seleção. A revisão abaixo não substitui avaliação humana especializada nem demonstra desempenho clínico.

**Dados conferidos:** treino contém 107 exemplos (44 `executar`, 30 `clarificar`, 13 `fora_escopo`, 20 `nao_respondível`); desenvolvimento contém 13 (11/1/1/0, respectivamente); 29 registros permanecem em quarentena. IDs e famílias de treino são distintos dos de avaliação; as inspeções textuais não descartam sobreposição semântica. Não há amostras de `nao_respondível` no desenvolvimento, e cada uma das outras duas classes minoritárias tem apenas um caso: seu recall individual varia entre 0% e 100% com um único acerto.

**Resultado empírico recuperado:** v7 terminou as 10 épocas e salvou métricas, mas o notebook terminou em ERROR no resumo. A época 10 teve loss de treino 0,2489, 98/107 acertos no próprio treino, loss de desenvolvimento 0,3874 e 12/13 acertos em desenvolvimento; matriz na ordem executar/clarificar/fora_escopo/nao_respondível: `[[11,0,0,0],[0,1,0,0],[1,0,0,0],[0,0,0,0]]`. Isso não prova generalização ou desempenho de `nao_respondível`. A versão v7 subponderava o último grupo de gradientes: não tratar suas métricas como resultado do código corrigido.

**Necessário para uma nova rodada exploratória:** preparar uma cópia privada do notebook e dos módulos locais atuais, com apenas treino e desenvolvimento; fornecer os hashes exigidos pela CLI/notebook e o diretório de modelo/tokenizer; checar que o notebook e o código empacotado estão sincronizados; fazer um ensaio de integração antes de consumir GPU. Fixar e registrar semente, configurações, identificação de dados/modelo/código, matriz e suporte por classe, loss por época, checkpoint selecionado exclusivamente por desenvolvimento e estado final do kernel. A validação local dos hashes serve à reprodutibilidade; autenticação independente não é pré-requisito para este experimento privado sob controle do operador.

**Não bloqueia a exploração privada, mas deve acompanhar qualquer resultado:** sobreposições semânticas não adjudicadas, dev pequeno sem `nao_respondível`, uma única semente, ausência de revisão independente, risco de importação em ambiente manipulado (`xfail` documentado) e ausência de decodificação estruturada completa. Esses limites impedem apresentar a rodada como validação independente, segurança clínica ou desempenho global.

**Evidência local:** `uv run pytest tests/test_treino_debertinha.py tests/test_treinar_cli.py tests/test_expansao_lote1.py -q` → 41 aprovados. Isso confirma os testes selecionados, não a execução do código corrigido em GPU. Não houve nova execução, publicação ou alteração do conjunto de teste nesta consolidação.

**Ensaio posterior de preparação, sem treinamento:** uma nova cópia em `/tmp/opencode/nlu-preflight-finetuning-19sa9v0q/` foi montada com o notebook, `__init__.py`, CLI e loader atuais; seus SHA-256 coincidiram com os arquivos locais. A cópia de dados contém somente `treino.jsonl` e `desenvolvimento.jsonl`. Com GPU simulada e o diretório local isolado do modelo, a célula de preparação e a validação dos dois arquivos passaram; a inicialização do tokenizer foi interceptada antes de carregar o modelo. O `Namespace` construído pelo notebook forneceu `modo=enunciado`, 10 épocas, acumulação 8, `lr_encoder=2e-5`, `lr_cabeca=5e-4`, balanceamento ativado e semente 42. Os hashes do ensaio foram calculados localmente para verificar sincronização, não aprovados de forma independente. Não houve GPU real, download, treinamento, publicação nem leitura do conteúdo do teste. A cópia é temporária e não é um pacote publicado ou validado no Kaggle; ainda falta verificar a execução completa e as métricas do código corrigido em GPU.

### Revisão final local do fluxo de fine-tuning

Esta leitura foi feita pelo próprio executor, **não é revisão independente**:

- `treino_debertinha.py:85-115`: o grupo final incompleto de gradientes é reescalado antes do passo do otimizador. Além do teste de um exemplo, `test_acumulacao_107_exemplos_residuo_tres_usa_media_do_grupo` compara uma época de 107 exemplos sintéticos, acumulação 8 e resíduo 3 com uma referência que calcula a média efetiva de cada grupo; passou em CPU com SGD e AdamW, sem pesos e com pesos de classe. Também confirmou diferença em relação à referência incorreta que divide o resíduo por 8. A referência é um cálculo independente, não uma revisão independente. O teste usa um modelo pequeno de logits fixos em float64 e taxa única: não demonstra comportamento em GPU, taxas discriminativas, modelo real ou desempenho do DeBERTinha; nenhum dado de avaliação foi carregado. Os exemplos são percorridos na ordem recebida, sem embaralhamento por época: registrar essa escolha ao comparar experimentos. Com balanceamento, `loss_treino` é a média das perdas ponderadas observadas durante a atualização; a loss de desenvolvimento não é ponderada e é calculada após a época. Não compará-las como se fossem a mesma métrica sobre o mesmo estado do modelo.
- `test_adamw_discriminativo_acumulacao_107_exemplos_residuo_tres` complementa o anterior: em CPU, modelo sintético com encoder e cabeça distintos em float64, pesos de classe, taxas `2e-5` e `5e-4`, 107 exemplos e acumulação 8. Os parâmetros e os estados `step`, `exp_avg` e `exp_avg_sq` de AdamW corresponderam à referência de médias de grupos; foram 14 passos, sendo o último de três exemplos. O estado do encoder diferiu da simulação que divide o último grupo por 8. O ensaio não usa o conjunto de teste e não demonstra GPU, float32, treinamento do DeBERTinha ou generalização.
- **Ensaio posterior com modelo real, CPU/float32:** `sagui-nlp/debertinha-ptbr-xsmall` carregado exclusivamente do cache local identificado pela revisão `f15ef7e1998ba249d1ec5e52a70a59903f984baa`, sem rede; duas cópias idênticas do modelo com cabeça de quatro classes, semente 42, dropout desativado e duas threads. Foram geradas 107 perguntas artificiais `Pergunta: Exemplo sintético {i}`, com rótulos `i % 4`, tokenização em limite 128 e pesos `[0.6, 0.9, 2.1, 1.3]`; nenhum dataset de avaliação foi lido. Uma cópia usou `treinar_epoca` com acumulação 8, a outra executou backward por exemplo dividido pelo tamanho efetivo do grupo (13 grupos de 8 e um de 3). Ambas usaram AdamW com `lr_encoder=2e-5`, `lr_cabeca=5e-4`. Após 14 passos, entre 200 tensores de parâmetros, as maiores diferenças absolutas foram `5.96e-8` nos parâmetros, `1.88e-8` em `exp_avg` e `2.33e-10` em `exp_avg_sq`; zero tensores ficaram fora de `rtol=1e-4`, `atol=2e-7`. Execução em PyTorch 2.15.0+cpu e Transformers 5.22.0 levou aproximadamente 28 segundos; houve aviso de depreciação de `torch.jit.script`. A referência é um cálculo independente feito pelo mesmo executor, não revisão independente. Este ensaio não valida T4/GPU, dropout real, outras sementes, conteúdo do treino real, generalização ou origem autenticada do cache; o código corrigido ainda não foi executado no Kaggle.
- **Procedimento executável com controle negativo:** o módulo `experiments.dataset_analitico.auditar_acumulacao_real` reproduz o ensaio anterior com uma terceira cópia que divide o resíduo por 8. A chamada abaixo exige que o diretório de modelo/tokenizer já exista, usa `local_files_only=True`, não lê nenhum arquivo do dataset e não salva pesos:

  ```bash
  uv run python -m experiments.dataset_analitico.auditar_acumulacao_real /caminho/local/do/snapshot
  ```

  Com o snapshot local citado acima, a saída foi `exemplos=107`, `passos=14`, `residuo=3`, `tensores_fora_tolerancia=0` e `controle_incorreto_detectado=true`; houve aviso de depreciação de `torch.jit.script`. O módulo retorna código 1 se a referência correta divergir ou se não detectar o controle incorreto. O teste `tests/test_auditar_acumulacao_real.py` cobre o controle com um modelo mínimo sintético; não testa automaticamente o snapshot real, que deve existir localmente. As limitações de CPU, dropout desligado e ausência de autenticação do snapshot continuam valendo.
- `treino_debertinha.py:118-164`: a avaliação registra loss, matriz de confusão e número de acertos para treino e desenvolvimento por época; `melhor.pt` é selecionado exclusivamente pela menor loss de desenvolvimento. Os suportes e recalls devem ser derivados da matriz; uma classe sem exemplos tem recall indefinido, não zero nem 100%. O checkpoint guarda modelo, otimizador, estados aleatórios e métricas, mas não salva o tokenizer nem fornece, por si só, fluxo de retomada na CLI; conservar o modelo/tokenizer e configuração usados junto às métricas.
- `treinar_cli.py:39-66`: antes de carregar o modelo são verificados treino e desenvolvimento; a preparação volta a conferir os arquivos. A configuração reporta semente, revisão, dispositivo, tempos e versões. Com modelo fornecido por caminho local, registrar também a identidade e a versão dos arquivos usados: o nome do diretório sozinho não identifica um snapshot.
- `uv run pytest tests/test_treino_debertinha.py tests/test_treinar_cli.py tests/test_expansao_lote1.py -q` → 41 aprovados. `uv run pytest tests/test_kaggle_notebook_auditoria.py -q -rx` → 13 aprovados e 1 `xfail`: pacote-pai externo pode ser selecionado. Esse caso descreve uma limitação de resolução de importação, não uma falha observada do ajuste em ambiente privado controlado; confirmar qual módulo foi de fato carregado no ensaio da próxima montagem. Não é justificativa para alegar isolamento em ambiente hostil.

**Decisão para a próxima rodada:** as limitações acima não bloqueiam, por si, uma execução privada exploratória com ambiente e artefatos controlados e identificados; continuam impedindo conclusões robustas de generalização e qualquer liberação clínica. A preparação local interceptada não é uma execução em GPU, e a correção dos gradientes ainda não possui resultado empírico em T4. A revisão semântica independente permanece pendente e não deve levar a ajustes adaptativos ao teste lacrado.

## Integridade das partições

- As partições v1 de desenvolvimento e teste têm os mesmos registros JSON, na mesma ordem, que as respectivas partições v0. Os bytes dos arquivos diferem, portanto não são cópias byte a byte.
- Treino não compartilha IDs ou famílias com desenvolvimento ou teste. Quarentena contém 29 registros, todos com pendências, sem IDs compartilhados com partições liberadas. Uma família ocorre tanto no treino quanto na quarentena; a separação dessas duas partes depende dos IDs e das pendências, não da família.
- As comparações de igualdade normalizada, similaridade de caracteres e mascaramento de dígitos são apenas heurísticas. Não comprovam ausência de vazamento semântico; históricos não foram avaliados semanticamente de forma exaustiva.
- O loader agora exige SHA-256 de cada partição fornecido pelo operador e compara os bytes efetivamente carregados; a garantia é condicional à obtenção do hash por um canal confiável e à revisão prévia da versão aprovada. O loader não consulta diretamente o corpus de quarentena; um atacante que controle também o hash aceito ainda poderá fornecer dados manipulados.

### Investigação adicional: históricos e fronteira do loader

Foram percorridas todas as 17 entradas de histórico em 9 exemplos liberados de treino, contra as 25 perguntas principais de desenvolvimento e teste. Esta inspeção não altera os arquivos nem usa o teste para treinar ou selecionar um modelo. `SequenceMatcher` sobre texto normalizado foi usado apenas para localizar pares para leitura, não como verificador semântico. Entre os pares examinados:

| Histórico de treino | Pergunta reservada | Similaridade lexical | Leitura contextual limitada |
|---|---|---:|---|
| `nlu-002` a `nlu-005`, primeiro item | teste `nlu-053`, `fam-37` | 0,790 | O histórico solicita contagem global sem filtro de data; a pergunta reservada acrescenta sexo ignorado/não preenchido. Compartilham molde de contagem, mas o filtro distintivo do teste não aparece naquele turno. |
| `nlu-041` e `nlu-042`, primeiro item | teste `nlu-051`, `fam-35` | 0,690 | O histórico filtra residência em duas cidades; a pergunta reservada filtra idade entre 1 e menos de 5 anos. Ambos não filtram data; os filtros centrais diferem. |
| `nlu-035` e `nlu-036`, primeiro item | teste `nlu-051`, `fam-35` | 0,626 | O histórico exclui influenza com classificação informada; a pergunta reservada filtra idade. Ambos não filtram data; os filtros centrais diferem. |

Estes três grupos são exemplos selecionados pelos maiores escores lexicais de seus históricos, não uma adjudicação completa de todos os pares nem prova de que outras paráfrases ou dependências conversacionais não vazam. Os demais históricos também foram comparados lexicalmente com as 25 perguntas principais; não foram feitas alterações de dados com base nas comparações.

Cobertura por conversa dos nove exemplos com histórico: `conv-01` (`nlu-002` a `nlu-005`, família `fam-01`) acumula filtros por classificação, evolução e residência; `conv-03` (`nlu-035` e `nlu-036`, `fam-27`) acumula exclusões de classificação; `conv-05` (`nlu-041` e `nlu-042`, `fam-29`) combina residência com classificação; e `conv-l1-01` (`exp1-072`, `fam-01`) contém a pergunta de contagem de residentes em Natal antes do turno que requer esclarecimento temporal. A análise deve considerar a composição dos turnos, não apenas cada frase isolada. Os pares destacados acima não substituem adjudicação especializada das conversas completas contra os cenários reservados.

Análise contextual adicional, realizada pelo autor desta auditoria, sem alterar exemplos ou selecionar parâmetros:

| Sequência de treino | Sobreposição que merece revisão | Distinção observável e limite da análise |
|---|---|---|
| `conv-01`, até `nlu-005` | teste `nlu-024`, `nlu-031` e `nlu-032` tratam de idade próxima a 60 anos; desenvolvimento `nlu-058` também combina COVID-19 e 60 anos ou mais | O treino acrescenta idade aos filtros acumulados de COVID-19, óbito e residência em Mossoró; o teste explora a definição ou os limites de idade, e `nlu-058` pede percentual. Compartilhar o conceito de limiar etário pode facilitar avaliação; diferenças de filtros não eliminam essa possibilidade. |
| `conv-01`, até `nlu-004` | desenvolvimento `nlu-018` menciona óbito pela doença e exclusão de outras causas | O histórico usa a mesma distinção para contagem em uma sequência filtrada; `nlu-018` pede percentual condicionado a cura ou óbito. Existe sobreposição de conceito e formulação, não necessariamente do cenário completo. |
| `conv-03`, `nlu-035` e `nlu-036` | desenvolvimento `nlu-045` e `nlu-046` exercita exclusões lógicas envolvendo influenza | Treino altera exclusões entre classificações com classificação informada; desenvolvimento distingue exclusão de uma combinação de exclusão de cada condição, envolvendo também residência. Há semelhança lógica, mas não equivalência estabelecida. |
| `conv-05`, `nlu-041` e `nlu-042` | desenvolvimento `nlu-045` e `nlu-046` também combina classificação e residência | Treino restringe uniões de classificações e municípios; desenvolvimento usa negação e diferencia composição lógica. A semelhança entre campos não decide se há vazamento do cenário. |
| `conv-l1-01`, `exp1-072` | desenvolvimento `nlu-037` a `nlu-039` e teste `nlu-014`, `nlu-047` e `nlu-056` envolvem tempo | O turno de treino pede esclarecimento sobre o eixo de 2022 após contagem de residentes; os reservados tratam de intervalos, troca ou combinação de eixos, ou de um eixo temporal insuficiente. Há sobreposição do tema temporal, com tarefas e filtros distintos. |

Estes são **riscos de sobreposição conceitual**, não comprovação de vazamento. A família `fam-01` de treino já pertencia à partição original; não houve reatribuição de registros com base nessa inspeção. A avaliação independente deve julgar cenários completos e o impacto para as perguntas reservadas sem usar seus resultados para ajustar a v1.

Reprodução histórica antes da correção: o registro quarentenado `exp1-014`, com três pendências, foi aceito quando projetado para um `treino.jsonl` temporário. Após a alteração, o loader exige um hash confiável externo e recusa a inserção se o hash aprovado original for mantido. Não há garantia contra quem possa substituir também o hash ou o código do verificador.

Reproduzir a prova do loader a partir da raiz do repositório, sem modificar o release:

```bash
uv run python - <<'PY'
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from experiments.dataset_analitico.contratos import Exemplo
from experiments.dataset_analitico.exportacao import Politica, exportar_generativo
from experiments.dataset_analitico.treino_debertinha import carregar_particao

base = Path('data/dataset_analitico/v1')
registros = [json.loads(s) for s in (base / 'release/quarentena.jsonl').read_text(encoding='utf-8').splitlines()]
exemplo = Exemplo.model_validate(next(x for x in registros if x['id'] == 'exp1-014'))
politica = Politica.model_validate_json((base / 'exports/politica.json').read_bytes())
with TemporaryDirectory(prefix='nlu-audit-') as pasta:
    caminho = Path(pasta)
    original = (base / 'exports/generativo/treino.jsonl').read_bytes()
    aprovado = hashlib.sha256(original).hexdigest()
    alterado = original + (json.dumps(exportar_generativo(exemplo, politica), ensure_ascii=False) + '\n').encode()
    (caminho / 'treino.jsonl').write_bytes(alterado)
    try:
        carregar_particao(caminho, 'treino', sha256_esperado=aprovado)
    except ValueError as erro:
        print('quarentena inserida rejeitada:', erro)
    else:
        raise AssertionError('alteração não detectada')
PY
```

## Treinamento e evidência experimental

- A versão utilizada na execução Kaggle v7 subponderava o grupo final incompleto de gradientes. A correção local normaliza esse grupo pelo número de exemplos que o compõem; as métricas da v7 continuam descrevendo a implementação anterior e não validam o código corrigido.
- A tokenização divide a sequência em blocos sem truncar, mas a agregação de CLS por média não oferece atenção cruzada entre blocos; preservar tokens não prova preservação do significado.
- O desenvolvimento contém 13 exemplos e não contém `nao_respondível`. A avaliação da classe e a generalização não foram demonstradas.
- O conjunto de teste permanece vedado para ajuste e seleção de modelo. As verificações de integridade não são avaliação de desempenho.

## Verificações realizadas

- `carregar_release(v1)` valida mestres e releases por reparticionamento; os conjuntos liberados têm 107/13/12 registros. Com a política de `v1/exports/politica.json`, `preparar_pacote` reproduziu os **12 arquivos**, incluindo manifesto, byte a byte. `verificar_exports` conferiu os outros 11 arquivos contra o manifesto e retornou SHA-256 do manifesto `48737f1fb41e27d18cbf74d5c1a13ff06aaa659f4043ad081839c6a4d0c88026`. Isto demonstra consistência com os mestres locais, não autenticidade contra alteração conjunta dos dados e do manifesto.
- Com o tokenizer local de `sagui-nlp/debertinha-ptbr-xsmall`, as sequências em modo `enunciado` de todos os 107 registros de treino e 13 de desenvolvimento foram reconstruídas exatamente a partir dos blocos, excluindo CLS/SEP e padding, nos limites 128 e 512: zero divergências. A maior entrada tinha 91 tokens em treino e 50 em desenvolvimento; nenhuma precisou de mais de um bloco nesses limites. O tokenizer disponível localmente não foi verificado por revisão imutável nesta medição; não se extrapola para outro tokenizer ou para teste.
- A regressão `test_acumulacao_normaliza_grupo_final_incompleto` compara o passo de SGD de um exemplo com acumulação 1 e 8. Antes da correção, falhou por fator 8; após a correção passou. O teste prova esse caso, não certifica todas as combinações de otimizador e precisão.
- O otimizador ignorava silenciosamente uma taxa discriminativa fornecida sozinha. A versão local agora rejeita taxas incompletas e modelos sem encoder e classificador quando as duas taxas são fornecidas. Os dois casos de taxa incompleta foram observados falhando antes da correção e passando depois; há também teste para a arquitetura incompatível.
- A execução experimental exige agora `--sha256-treino` e `--sha256-desenvolvimento`; os digests devem vir de um registro externo confiável de versão aprovada. O teste de ausência de hash falhou antes da implementação e passou depois. Um teste adicional insere a projeção de `exp1-014` no treino e verifica rejeição com o digest original, além de aceitação dos 107 exemplos originais com o mesmo digest. Os bytes são lidos uma única vez e verificados antes do parse. Compatibilidade: chamadas anteriores ao loader/CLI/notebook precisam passar os hashes explícitos. A mudança não foi enviada ao Kaggle nem executada em GPU.
- Teste local do fluxo `treinar_cli.principal`: encoder e tokenizer substituídos por versões mínimas locais; com hashes corretos, uma época gravou os hashes nas métricas; com arquivo de treino modificado e hash original, houve `ValueError` sem carregar tokenizer ou modelo e sem criar diretório de saída. O teste não exercita download, notebook, autenticação do hash ou GPU.
- Resultados do Kaggle v7: evidência local preservada em `/home/alerrandro/opencode-auditoria-nlu/execucao-v7/metricas.json` (SHA-256 `fa3158b91eaebe24b0198a9198ce4ad5f48aa203bc07ae2d423ac92b4679332f`). Kernel terminou com ERROR após produzir métricas, não com status COMPLETE. Sem o artefato da execução anterior, não é possível inferir que ela não ocorreu nem atribuir causalidade entre regimes diferentes.
- Verificação local após a fronteira por hash: `uv run pytest -q` → 973 aprovados, 2 avisos de depreciação; Ruff nos arquivos do loader, CLI e seus testes → sem erros. Anteriormente, o comando mais amplo `uv run ruff check experiments/dataset_analitico/ tests/ --output-format concise` reportou 22 ocorrências em outros testes; não foram corrigidas nesta auditoria.

## Avaliação final e pendências

**Conclusão da auditoria:** limitações metodológicas e experimentais permanecem abertas. Elas não impedem uma rodada exploratória privada sob controle do operador, com as ressalvas da síntese inicial; a entrega **não está validada para integração de produção nem uso clínico**. As questões abaixo seguem registradas:

1. Revisão especializada e independente de possíveis vazamentos semânticos, incluindo históricos, sem adaptar treino ou hiperparâmetros aos exemplos de teste. Os testes existentes de distância textual e substituição de dígitos não são julgadores semânticos.
2. Distribuir os hashes aprovados por canal independente e confiável, com controle de revisão da versão do dataset. A implementação local exige hashes explicitamente, mas não autentica o operador que os fornece; se dados e hash forem controlados pelo mesmo agente, não há proteção contra adulteração conjunta.
3. Revisão de código independente da implementação e desta auditoria; a tentativa anterior falhou por limite de uso. Nenhuma revisão independente é alegada.
4. Para avaliar a correção dos gradientes em GPU, congelar configuração e executar uma nova experiência aprovada, com artefatos e hashes; a v7 não comprova a implementação corrigida.

Não considerar as heurísticas atuais como certificação de segurança ou de ausência de vazamento. Não há validação humana especializada, desempenho clínico ou evidência de generalização aqui.

## Procedimento de verificação de origem para treino futuro

**Situação atual:** não há registro autenticado da versão v1 neste repositório: `data/dataset_analitico/v1/exports/manifesto.json` e os dados v1 estão não rastreados. Os seguintes valores são **observações locais, não uma aprovação nem uma âncora de confiança**:

| Arquivo generativo local | SHA-256 observado |
|---|---|
| `treino.jsonl` | `5c9da3e96a861075cf12129651138fd7a5fe0c3bf8f4cf0d2e6e357c5d7387db` |
| `desenvolvimento.jsonl` | `83bb12f69729062a57a42ae064cb780b2e87e63bff5f2df6723fc4110716036f` |

Os arquivos correspondentes no pacote local preparado em `/tmp/opencode/revisao-kaggle-upd/dataset/` apresentaram os mesmos hashes. Isso não verifica o dataset efetivamente montado em uma execução Kaggle, nem autentica quem aprovou os dados. O `treinar_cli.py` local observado tem SHA-256 `b7add6ecb67a39bba2fba6b0d72fa46347de0f78784f90f0f7b8b5603dd30427`, diferente da cópia preparada para Kaggle `c5fa7d5b0b7aacf4fb64606203b031a1878d70586f9dcbd93c4ee5aec90e41f1`; esta cópia anterior não implementa a fronteira atual. Não executar o notebook antigo como validação do loader novo.

### Protocolo proposto antes de qualquer execução

1. Um responsável autorizado deve revisar e aprovar os arquivos de treino e desenvolvimento, o código do loader e a configuração; registrar seus hashes exatos e identificação de versão em **registro autenticado independente** do diretório que será distribuído. Conferir a identidade do responsável e da chave por canal independente. Uma assinatura ou commit assinado só estabelece a origem quando a chave de assinatura for verificada contra uma identidade previamente confiável; não transforma, por si só, dados não revisados em dados aprovados. Nenhum registro autenticado ou aprovação é alegado aqui.
2. Distribuir apenas `treino.jsonl`, `desenvolvimento.jsonl`, os módulos estritamente necessários e o tokenizer/modelo aprovados. Não incluir arquivos, gabaritos ou conteúdo da partição de teste no pacote nem no processo de treinamento. Antes de publicar ou enviar qualquer pacote, conferir também as dependências e hashes do código: conferir apenas `treinar_cli.py` não garante a identidade de `treino_debertinha.py`.
3. No ambiente de execução, obter `SHA_TREINO_APROVADO` e `SHA_DEV_APROVADO` do registro autenticado por canal independente, **não calculá-los do pacote recebido nem confiar em manifesto recebido junto com ele**. Em um diretório que contenha somente os arquivos permitidos, verificar:

```bash
set -euo pipefail
: "${SHA_TREINO_APROVADO:?obter hash aprovado por canal independente}"
: "${SHA_DEV_APROVADO:?obter hash aprovado por canal independente}"
printf '%s  %s\n' "$SHA_TREINO_APROVADO" treino.jsonl | sha256sum --check --strict
printf '%s  %s\n' "$SHA_DEV_APROVADO" desenvolvimento.jsonl | sha256sum --check --strict
```

Verificação local do trecho acima com valores observados, apenas como teste funcional: os dois arquivos retornaram `OK`; ao substituir o hash de treino por 64 zeros, o comando retornou código 1 e `treino.jsonl: FAILED`; ao omiti-lo, retornou código 1 antes de comparar arquivos. Esta simulação não constitui autenticação dos valores usados.

4. Somente se a verificação de dados **e de código** passar, fornecer os mesmos valores como `--sha256-treino` e `--sha256-desenvolvimento` à CLI atual; o loader os confere novamente contra os bytes que efetivamente interpreta. Registrar versão do dataset, hashes, versão de código, modelo/tokenizer e ambiente nas métricas. A CLI local valida treino e desenvolvimento antes de carregar modelo/tokenizer e repete a verificação ao preparar os dados para treino. Em notebooks que chamam `principal` diretamente, os dois atributos também são obrigatórios.
5. Em caso de hash ausente, divergente ou origem não autenticada, interromper; não recalcular um novo hash para tornar a verificação verde. Proteção depende de o código verificador e os hashes aprovados não serem controlados pelo mesmo adversário que altera os dados; ela não resolve contaminação já presente na versão aprovada nem substitui revisão semântica.

### Inspeção local da integração Kaggle, sem execução de treino

Inspecionadas somente as cópias locais `/tmp/opencode/revisao-kaggle-upd/kernel/notebook.ipynb`, seu `kernel-metadata.json` e `/tmp/opencode/revisao-kaggle-upd/dataset/`; isso **não verifica o conteúdo montado no Kaggle** nem implica que a versão remota atual tenha sido consultada. Nenhum pacote foi publicado, modelo baixado ou treinamento executado nesta inspeção.

1. O `argparse.Namespace` construído na célula de treino não contém `sha256_treino` nem `sha256_desenvolvimento`, enquanto `treinar_cli.principal` atual acessa ambos obrigatoriamente. A chamada local ao `principal` com o mesmo `Namespace`, substituindo apenas as dependências de carregamento e bloqueando a função de treino, terminou em `AttributeError: 'Namespace' object has no attribute 'sha256_treino'`, antes de chamar o treino. Logo, copiar apenas o código atual para o pacote não torna o notebook compatível.
2. A célula de preparação fixa o hash `c5fa7d5b0b7aacf4fb64606203b031a1878d70586f9dcbd93c4ee5aec90e41f1` para a CLI antiga; a CLI atual local tem hash `b7add6ecb67a39bba2fba6b0d72fa46347de0f78784f90f0f7b8b5603dd30427`. O loader empacotado também difere do loader atual (`ed440c7a5994ad4466295971174caa9e7024397d14088946be01ed7d04fc0227` versus `d42684792e9042a3f7d42c71eb5ecddbaef95bdd3ce09ac0b2b0af52cae92559`). A asserção antiga impediria a CLI atual e não autentica o loader.
3. A célula de resumo chama `json.dumps`, mas nenhuma célula de código importa `json`; essa é a causa observada do erro de resumo na v7. A compilação estática das três células passa e, por isso, isoladamente não detecta o erro de nome em execução.
4. O pacote local contém `treino.jsonl`, `desenvolvimento.jsonl`, política, metadados e código; a listagem não inclui arquivo da partição de teste. O `kernel-metadata.json` declara duas fontes, GPU e execução privada, sem internet. Isso não certifica conteúdo dos datasets remotos ou de arquivos montados na execução.
5. O notebook usa busca por `model.safetensors` com `next(...rglob(...))`, sem fixar um caminho de origem ou verificar o hash dos pesos/tokenizer nessa célula. A origem do modelo precisa ser fixada e autenticada antes de uma execução futura; uma busca ambígua não é evidência de identidade.

**Conclusão:** a integração local notebook/pacote/CLI atual é incompatível e **não deve ser enviada como está**. Uma futura correção deve incluir os dois hashes aprovados no `Namespace` por canal confiável, atualizar e verificar os módulos juntos, importar `json` e fixar/verificar artefatos do modelo. A validação aqui é estática e o ensaio de interface usou dependências falsas; não substitui teste completo do notebook nem execução no ambiente Kaggle.

### Correção local posterior da integração

Foi criada uma nova cópia `experiments/dataset_analitico/kaggle_auditoria.ipynb`, sem sobrescrever o notebook inspecionado acima. Ela passa os hashes de treino e desenvolvimento de variáveis externas obrigatórias para o `Namespace`, importa `json`, verifica os hashes externos da CLI e do loader antes de importá-los, recebe o caminho do modelo de forma explícita e não remove checkpoints. Os três testes de regressão do notebook falharam antes dessas alterações e passaram depois.

Uma cópia de ensaio foi montada em `/tmp/opencode/revisao-kaggle-corrigido-local/`, separada da cópia anterior, com notebook, CLI e loader idênticos aos arquivos locais pelo SHA-256, além de treino, desenvolvimento e política. Não contém metadados de publicação Kaggle e **não é um pacote aprovado para envio**. Num ensaio local, usando GPU simulada, caminho do modelo fictício e funções de carregamento substituídas, a célula de preparação foi executada com a raiz de entrada adaptada para o diretório temporário; o `Namespace` foi construído e `principal` repassou os dois hashes a um interceptor que interrompeu a execução antes de iniciar treinamento. Os hashes usados nesse ensaio foram calculados das próprias cópias e servem somente ao teste de integração, não à autenticação.

Verificação posterior: `uv run pytest -q` → 978 aprovados, 2 avisos; Ruff nos módulos e teste do notebook → sem erros. Não houve publicação, download nem execução de treinamento ou GPU. O modelo/tokenizer ainda não tiveram identidade verificada pelo notebook; aprovação, registro independente dos hashes, revisão de código e integração efetiva no Kaggle continuam pendentes. A conclusão de incompatibilidade acima refere-se à cópia antiga, que foi preservada.

### Verificação local de modelo e tokenizer

O notebook local `experiments/dataset_analitico/kaggle_auditoria.ipynb` foi posteriormente ampliado para exigir um diretório de modelo isolado com exatamente cinco arquivos regulares, não links simbólicos, e comparar cada arquivo com SHA-256 externo antes de chamar `principal`. A lista fechada rejeita arquivos extras, inclusive possíveis alternativas de pesos ou configuração. As variáveis esperadas são `SHA_MODELO_APROVADO`, `SHA_CONFIG_MODELO_APROVADO`, `SHA_TOKENIZER_APROVADO`, `SHA_CONFIG_TOKENIZER_APROVADO` e `SHA_TOKENS_ESPECIAIS_APROVADO`; `DIR_MODELO_APROVADO` deve apontar para esse diretório isolado. O diretório antigo `/tmp/opencode/kaggle_nlu/dataset` também contém dados e código, portanto não satisfaz essa nova regra.

Uma cópia local isolada em `/tmp/opencode/nlu-modelo-auditoria-isolado` foi confrontada, sem rede e sem carregar pesos, com o snapshot local do cache Hugging Face identificado pelo caminho `models--sagui-nlp--debertinha-ptbr-xsmall/snapshots/f15ef7e1998ba249d1ec5e52a70a59903f984baa`: todos os cinco arquivos apresentaram hashes iguais. Os valores observados foram:

| Arquivo | SHA-256 observado |
|---|---|
| `model.safetensors` | `f9dfb9c0706ff56d203f7ffd40635fc72b7e572fc385144afbdb8446e7345d4f` |
| `config.json` | `42e25498ca15f56089364ed9587e4148ba2cda2df5b60020c8522d0507e9f49d` |
| `tokenizer.json` | `ed180f9ed503fd006a32e079d2bdacec92fcd4ba51899b3fdcb52f1163decf32` |
| `tokenizer_config.json` | `856c0b28c369e8aaff471148b2eae515cac73bc19d35867336088be873983b2d` |
| `special_tokens_map.json` | `311de3f4eed9d76a43bf0d71f10e62e086ca65ccce9f15d5da0d2098bf519ecc` |

O teste `test_verificacao_de_modelo_recusa_arquivo_modificado` falhou inicialmente pela ausência de verificação e, após a alteração, confirmou aceitação dos cinco arquivos sintéticos correspondentes, rejeição de tokenizer alterado e de arquivo extra. A função extraída da célula do notebook também aceitou os cinco arquivos reais isolados quando comparados aos hashes calculados do cache local.

**Limites:** o nome do diretório de snapshot e a igualdade com o cache não autenticam a origem desse cache. Nenhum desses hashes foi aprovado por canal independente; não houve consulta remota, download, carregamento do modelo, GPU ou treinamento. A versão nova do notebook não foi copiada para a montagem anterior em `/tmp/opencode/revisao-kaggle-corrigido-local/`, que permanece desatualizada, nem publicada. O verificador pressupõe que os arquivos permaneçam inalterados entre a verificação e o carregamento posterior; um agente capaz de alterar código, hashes aprovados ou arquivos nesse intervalo está fora da garantia. A revisão independente e a verificação da integração efetiva no Kaggle seguem pendentes.

### Ensaio integrado posterior, sem treinamento

Foi criada uma nova cópia local em `/tmp/opencode/revisao-kaggle-modelo-v2/`, sem sobrescrever as montagens anteriores. O notebook e os dois módulos copiados tiveram hashes confrontados com os arquivos atuais do repositório e coincidiram. O notebook de ensaio tem SHA-256 `fca5e286dea56657fef1dde52a5a432623f5e1de5f3b0f2efcae1299991fc5f9`; igualdade de hashes locais não é autenticação ou aprovação. A cópia usa separadamente o diretório de modelo `/tmp/opencode/nlu-modelo-auditoria-isolado` e não é pacote de publicação Kaggle.

Apenas a célula de preparação foi executada com GPU simulada e raiz de entrada redirecionada para a cópia local. Com os cinco arquivos reais e hashes calculados localmente, retornou `modelo_real_cinco_arquivos: ACEITO`. Com arquivos sintéticos temporários e seus hashes iniciais: ausência de `config.json` foi rejeitada por lista divergente; tokenizer alterado foi rejeitado por SHA-256 divergente; arquivo extra foi rejeitado por lista divergente. A célula de treino não foi executada. O teste automatizado `test_celula_preparacao_verifica_modelo_sem_treinar` reproduz os quatro casos com arquivos sintéticos e GPU simulada.

Limitações permanecem: os valores usados para o ensaio não foram autenticados de forma independente; a execução real em Kaggle, os pesos após sua abertura por Transformers, a imutabilidade dos arquivos entre verificação e uso e a integridade de bibliotecas/dependências não foram verificadas. A revisão independente e a origem aprovada dos hashes continuam pendentes.

### Revisão dos caminhos de verificação e uso

- **Módulo já carregado — lacuna reproduzida e corrigida localmente:** anteriormente, a preparação conferia os arquivos e alterava `sys.path` sem conferir `sys.modules`; um módulo sintético anterior permanecia selecionável pelo import seguinte. O notebook local agora interrompe com `RuntimeError` se `experiments` ou qualquer submódulo `experiments.*` já estiver carregado, orientando reiniciar o kernel, sem remover módulos de memória. Os testes de módulo filho e pacote pai previamente carregados falharam antes e passaram após a alteração; um cenário sem pré-carregamento também passou. Isso é uma barreira conservadora, não uma autenticação completa do processo: não protege contra alteração após a checagem, import hooks maliciosos, código do próprio notebook adulterado ou dependências externas. Hashes dos dois módulos não autenticam `__init__.py`. A montagem local anterior e o Kaggle não foram atualizados com esta correção.
- **Ordem de carregamento — corrigida localmente:** anteriormente `treinar_cli.principal` inicializava tokenizer e encoder antes de validar os hashes. Agora valida ambos os arquivos antes da inicialização do modelo; `test_rejeita_dados_adulterados_antes_de_carregar_modelo`, parametrizado para treino e desenvolvimento, falhou nos dois casos antes da correção e passou depois, sem carregar modelo nem iniciar treino. `executar_treinamento` continua verificando os bytes novamente no uso, de modo que uma alteração entre a pré-verificação e a leitura de treino é rejeitada. A inicialização do dispositivo na célula anterior do notebook não é coberta por esse teste. A cópia anterior do pacote Kaggle não contém esta alteração.
- **Links no modelo:** `test_verificacao_modelo_recusa_link_simbolico` substitui um tokenizer sintético por link para conteúdo idêntico e confirmou rejeição pelo verificador do notebook. Isso não elimina corrida entre validação e uso nem protege o diretório pai contra alteração posterior.
- **Uso fora do notebook:** o verificador de modelo é definido na célula de preparação do notebook. A chamada direta da CLI não impõe, por si, os cinco hashes do modelo; a mesma proteção não pode ser presumida para todos os pontos de entrada.

Os ensaios acima são locais e com dependências ou dados sintéticos; não autenticam código, modelo, hashes ou runtime Kaggle. Nenhum dataset de teste foi empregado no ajuste de modelo.

### Cadeia de importação e pontos de entrada — revisão reproduzível

Na cópia `/tmp/opencode/revisao-kaggle-cli-v3/dados-expandidos/codigo/experiments/dataset_analitico/`, a análise AST encontrou `treinar_cli.py` importando `treino_debertinha` relativamente; esse loader não tem imports relativos, e o `__init__.py` observado contém apenas uma docstring. O hash observado do `__init__.py` é `c6c1284e185a3b3d9685a876b595387c93ae10b41bb61216d9dbe27346d150bb`, mas o notebook **não o confere**. Os módulos também dependem de bibliotecas do ambiente, que não são autenticadas por esse mecanismo. O pacote de ensaio v3 não inclui `kaggle.py`; portanto o preflight de exports não está disponível a partir dele como módulo empacotado. O notebook chama `treinar_cli.principal`; executar a CLI diretamente contorna a verificação de modelo/tokenizer específica da célula do notebook.

Ensaio local histórico, antes da correção: foram criados arquivos sintéticos temporários, dois módulos com hashes correspondentes e um `__init__.py` sintético que apenas levantava `RuntimeError('INIT_NAO_VERIFICADO_EXECUTADO')`. A célula de preparação aceitou os hashes de CLI e loader; a importação posterior executou o inicializador e produziu `INIT_NAO_VERIFICADO_EXECUTADO`. GPU foi simulada; nenhum modelo foi carregado. A barreira contra módulos pré-carregados não impedia essa execução porque o inicializador era encontrado **depois** da preparação.

Correção local posterior: a célula também exige `SHA_INIT_APROVADO`, fornecido externamente, e compara o SHA-256 do `__init__.py` de `dataset_analitico` antes de acrescentar o caminho e importar o pacote. Os casos de arquivo adulterado e hash ausente falharam antes da correção e passaram depois; a montagem válida continua aceita nos testes sintéticos. Não houve treinamento ou publicação. A correção é condicional à confiança no hash e não autentica o código do notebook, pacotes-pai, import hooks, dependências nem alterações entre verificação e importação. As cópias anteriores do pacote local e remoto não foram atualizadas.

Verificação direcionada posterior: `uv run pytest tests/test_kaggle_notebook_auditoria.py -q` → 13 aprovados; `uv run ruff check tests/test_kaggle_notebook_auditoria.py` → sem erros. É necessário autenticar toda a cadeia de inicialização e definir os pontos de entrada permitidos antes de afirmar que o código efetivamente executado é o aprovado. A identidade e a distribuição dos valores confiáveis, import hooks, dependências e alterações entre verificação e uso continuam fora da garantia demonstrada.

### Resolução do pacote-pai após verificar `__init__.py`

A montagem local v3 contém `codigo/experiments/` sem `__init__.py` no pacote-pai e `dataset_analitico/__init__.py` no filho. Foi montado, em diretório temporário, um ambiente sintético com esses mesmos formatos: três arquivos do filho com hashes fornecidos e conferidos, e um segundo diretório em `sys.path` contendo um pacote regular `experiments/__init__.py`. Depois de a célula de preparação aceitar os três hashes, a importação de `experiments.dataset_analitico.treinar_cli` executou o inicializador do pacote-pai externo (`PACOTE_PAI_EXTERNO_EXECUTADO`). Isso ocorre porque a resolução de pacote namespace pode selecionar um pacote regular encontrado posteriormente em `sys.path`, apesar de o caminho do código verificado ter sido inserido primeiro. GPU foi simulada; não houve carregamento de modelo ou treinamento.

O teste reproduzível `test_celula_preparacao_verifica_modelo_sem_treinar[pai_externo]` usa `importlib.util.find_spec` para verificar a seleção do pacote-pai sem executar o inicializador externo. Está marcado como `xfail` estrito porque a seleção externa ainda ocorre: `uv run pytest tests/test_kaggle_notebook_auditoria.py -q -rx` → 13 aprovados e 1 `xfail`; Ruff no teste → sem erros. A verificação do filho, por si só, não autentica o pacote-pai nem garante qual código será importado. A chamada direta da CLI também não passa pelas verificações específicas do notebook. Esse resultado é local e sintético, não demonstra que o ambiente Kaggle remoto esteja comprometido.

### Ensaio da CLI atual em cópia isolada

Foi criada a montagem local `/tmp/opencode/revisao-kaggle-cli-v3/`, sem sobrescrever as anteriores. As cópias de `treinar_cli.py` e `treino_debertinha.py` foram comparadas por bytes aos arquivos locais; seus SHA-256 observados foram, respectivamente, `9ce4836f7a3329ec7c4f6ae328b93343fde8968d401146206b3f4b22a7e44537` e `d42684792e9042a3f7d42c71eb5ecddbaef95bdd3ce09ac0b2b0af52cae92559`. A montagem contém treino, desenvolvimento, notebook e código, sem arquivo de teste listado; não é pacote de publicação aprovado.

Em processo local isolado foi importada a CLI **da própria cópia**, com arquivos sintéticos temporários e os carregadores substituídos por sentinelas. Com hash original e treino adulterado, retornou `SHA-256 divergente para treino` antes de chamar os carregadores; com desenvolvimento adulterado, retornou `SHA-256 divergente para desenvolvimento` nas mesmas condições. Com ambos os arquivos íntegros, os hashes foram aceitos e a inicialização foi interceptada, sem carregar o modelo nem treinar. Nenhum diretório de saída foi criado nos três casos. Não houve publicação, treinamento ou leitura do conteúdo de teste nesse ensaio.

Os hashes usados no teste foram calculados dos próprios dados sintéticos, não autenticados. O ensaio prova a ordem de validação da CLI copiada, não sua execução real no Kaggle, autenticidade do pacote, verificação de pesos/tokenizer ou revisão independente. A montagem não recebeu metadados de publicação; os arquivos antigos e o ambiente remoto foram preservados.
