# NLU v7 — E1: contrato K5 e caminho de treinamento

Estado: E1 concluída e verificada, com falha pré-existente de complexidade
explicitamente preservada abaixo.
O contrato não representa um modelo v7 treinado nem uma integração HTTP.

## Contrato e compatibilidade

Uma implementação canônica em `src/epidemai/nlu/`, sem cópias experimentais:

| Campo/API | Legado K4 | Novo K5 |
|---|---|---|
| `AnotacaoNLU.versao` | `1.0.0` | `2.0.0` |
| `versao_contrato` no modelo/decoder/config | default `1.0.0` | explícito `2.0.0` |
| ordem das decisões | executar, clarificar, fora_escopo, nao_respondível | mesmas quatro + documental |
| `classes_decisao` na configuração | opcional, se presente deve coincidir | obrigatória e ordenada |
| cabeça de decisão | quatro saídas | cinco saídas |
| pesos de classe da perda | quatro | cinco |

`decisoes_para_versao()` é a fonte única da ordem. Não inferir versão pelo tamanho
dos pesos nem aceitar reordenação silenciosa. Um componente documental exige
anotação `2.0.0`; versões desconhecidas ou pares ouro/previsão incompatíveis falham.
BIO, CRF, pooling/contexto de spans e cabeças relacionais v6 foram preservados.

`inferir_preparado` deriva a versão do modelo; uma divergência explícita falha.
Decoder e fallback preservam a versão escolhida. Documental recebe a mesma
checagem conservadora de margem das arestas que o analítico.
O conversor histórico `PedidoMisto`, ainda K4, rejeita documental explicitamente:
não transforma conteúdo documental em consulta analítica.

## Metadados e carregamento offline

Antes do encoder, os consumidores verificam versão, ordem das classes, revisão
e compatibilidade da cabeça. K5 exige esses metadados no `config` embutido do
checkpoint, não somente numa configuração externa.
O caminho experimental também verifica os metadados redundantes presentes.

Checkpoint registra configuração/hash, classes, revisão do tokenizer, época,
ambiente, origens e hashes dos conjuntos utilizados na seleção/calibração.
Metadados não provam qualidade semântica nem reproduzem, sozinhos, um experimento.

O campo `modelo` pode localizar um diretório offline ou um repositório HF:
igualdade textual de localizadores não é uma verificação de arquitetura.
Não hardcodificar o caminho Colab histórico para permitir sua leitura.
Revisão, classes, arquitetura efetiva e integridade dos snapshots continuam
sendo fronteiras de validação.

Limiares da seleção de época e da calibração posterior têm origens distintas.
Comparar indiscriminadamente toda a configuração embutida com a externa
reintroduziria a incompatibilidade 54/56 documentada em E0.
Permitir candidatos/limiares externos distintos não autoriza mudar classes ou
revisão nem resolve a cronologia histórica da seleção v6.

## Treino, calibração e não promoção

- Alvos e perda usam a versão da anotação/modelo; rótulos e formas incompatíveis
  falham explicitamente.
- K5 exige `dev_calibracao` separado de treino e desenvolvimento interno,
  com manifesto/hash e disjunção de IDs/famílias.
- CLI adiciona `--manifesto-dev-calibracao` e
  `--sha256-manifesto-dev-calibracao`; os arquivos mantêm o papel de
  desenvolvimento, distinguido pela origem registrada.
- Época: score estrutural composto continua primário, com recall das cinco
  classes; risco estrito desempata antes da loss. Abstenção total não vence
  simplesmente por produzir zero ações indevidas.
- Limiares e política final K5 usam somente o dev de calibração; o critério
  principal é estrito. O risco operacional não o substitui.
- Nenhuma política elegível: `politica_selecionada=None`,
  `resumo_selecionado=None`, `criterios_atendidos=False`.
  O ciclo salva `calibracao_reprovada.json` e interrompe a promoção, sem escolher
  o candidato “menos ruim”. O checkpoint intermediário não é um artefato promovido.
- Tetos de risco rejeitam booleanos, não números, NaN/infinito e valores fora
  de `[0,1]`; `None` só é válido para o teto opcional de erro de cadeia.

## Avaliação e perda

K5 implementa a referência de E0 com anotações reais: associação por offsets
canônicos, IDs locais renomeáveis, Unicode, decisões e pré-requisitos.
Spans omitidos penalizam recall/cadeia; insumos ausentes ou incorretos de uma
ação liberável produzem alerta. Uma pergunta conta no máximo uma vez no risco.

O critério estrito examina `executar` e `documental`, compara conjuntos de
arestas diretas por igualdade e verifica ancestrais. K4 mantém sua semântica
histórica, inclusive o tratamento mais permissivo de arestas adicionais.
Métricas operacionais K5 reutilizam IoU, fecho transitivo e bloqueio; não são
cópias da métrica estrita nem autorização para executar HTTP.

Falhas técnicas preservam a versão e permanecem nos denominadores; um global
ouro com falha técnica não vira acerto por ambas as estruturas estarem vazias.
Com zero aceitos, risco K5 é `null` e não há política elegível.
O dimensionamento histórico de 618 por classe não é aplicado como gate K5.

## Evidência e limites

Ambiente de verificação isolado:

```bash
UV_PROJECT_ENVIRONMENT=/tmp/opencode/epidemai-v7-py312 \
  uv sync --locked --all-extras \
  --python ~/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12
```

Sincronização: exit 0, Python 3.12.13, torch 2.15.0+cpu.
Sem alterações em `uv.lock`, dependências declaradas ou `.venv` do usuário.
Testes usam encoder/tokenizer falsos, não modelos baixados, LLM vivo ou GPU.

Novos testes:

- `tests/test_nlu_k5_runtime.py`: contrato, forward, decoder, metadados e imports.
- `tests/test_nlu_k5_treino.py`: alvos/loss/backprop e incompatibilidades.
- `tests/test_nlu_k5_cli.py`: separação dos papéis, seleção/calibração/checkpoint,
  falhas e atualização integrada com modelo real sobre encoder/tokenizer falsos.
- `tests/test_nlu_k5_avaliacao.py`: 16 casos normativos E0, offsets/Unicode,
  risco/abstenção, métricas operacionais e validação dos tetos.

Ordem dos testes: runtime, treino e correções posteriores têm evidências RED
antes do fix. O primeiro conjunto de avaliação foi comparado ao baseline
retrospectivamente; não alegamos TDD cronológico nessa primeira implementação.
O teste integrado é uma prova de composição e passou na primeira execução;
não é uma medida de qualidade de um modelo treinado em corpus v7.

### Fechamento

Gates executados com `UV_PROJECT_ENVIRONMENT=/tmp/opencode/epidemai-v7-py312`,
mantendo os alvos originais do Makefile:

| Comando | Exit | Resultado |
|---|---:|---|
| `make lint` | 0 | sem erros |
| `make arquitetura` | 0 | contratos de imports aprovados |
| `make format-check` | 0 | escopo incremental original |
| `make type-check` | 0 | escopo incremental original |
| `make verificar-testes` | 0 | 1 teste; assertions antigas preservadas |
| `make test-fast` | 0 | 1.736 passed, 1 xfailed, 3 deselected, 4 warnings |
| `make test-all` | 0 | 1.739 passed, 1 xfailed, 4 warnings |
| `make audit` | 0 | nenhuma vulnerabilidade conhecida encontrada |
| `uv build --out-dir /tmp/opencode/epidemai-v7-e1-dist` | 0 | wheel e sdist construídos |
| `git diff --check` | 0 | diff íntegro |

Logs: `/tmp/opencode/e1-gate-<alvo>.log`, incluindo `e1-gate-build.log`.
Tempos observados: 71,42 s no fast; 170,77 s no completo.
O xfail é preexistente: cenário `pai_externo` em
`tests/test_kaggle_notebook_auditoria.py`, namespace do pacote-pai no notebook
legado. As quatro warnings vêm de testes/bibliotecas existentes: TestClient,
TorchScript, conversão de tensor para escalar e fork multithread.
Não foram adicionadas exceções para ocultá-las.

Inspeção do wheel: 61 entradas, runtime NLU incluído,
`experiments/`, `data/` e `tests/` ausentes.
Lock e manifesto de dependências sem diff.

Probe adicional em Python 3.12.13/torch 2.15.0+cpu: checkpoint v6 oficial com
SHA-256 `c39f093c528a5d6090a9d68c87aba98fd84a1e0d9828d673b5675da15c5f8a98`
aceito por `validar_metadata_checkpoint` e `_validar_metadata_consumidor`,
**exit 0**, cabeça `(4,768)`. O probe verificou localizador offline e grade
54/56 sem carregar encoder, executar inferência ou acessar reserva.
É compatibilidade de leitura/metadados, não nova avaliação do modelo v6.

`make complexidade` passou com **exit 0** após a refatoração em auxiliares
privados dos cinco blocos anteriormente acima do teto Xenon (sem alterar contratos públicos):

| Bloco refatorado | Complexidade anterior → atual |
|---|---|
| `compor_plano` (`src/epidemai/composicao_nlu.py`) | 53 (F) → rank <= C |
| `parametrizar_span` (`src/epidemai/parametrizacao.py`) | 96 (F) → rank <= C |
| `consultas_externas.executar` | 33 (E) → rank <= C |
| `Operacao.validar` (`src/epidemai/consultas_externas.py`) | 25 (D) → rank <= C |
| `ServicoNLU.__init__` (`src/epidemai/nlu/servico.py`) | 21 (D) → rank <= C |

Adicionalmente, o patch pós-E1 endereçou as lacunas identificadas antes de `E2`:
- canonização de preâmbulos de cortesia (`1c`) com `trecho_saneado_v6` em `src/epidemai/nlu/canon_trecho_nlu.py` e adição de `"documental"` em `JUSTIFICATIVAS` (`src/epidemai/nlu/decodificacao_nlu.py`);
- preservação integral da telemetria (`melhor_epoca`, `limiares_calibrados`, `calibracao_limiares`, `historico`) em `calibracao_reprovada.json` quando a calibração seletiva K5 reprova;
- suporte completo a chaves K5 e `manifesto_dev_calibracao` em `experiments/dataset_analitico/pacote_kaggle_nlu.py` e `ponte_kaggle_nlu.py`;
- criação dos validadores estritos `experiments/dataset_analitico/particoes_nlu_v7.py` (incluindo `v6_treino_migrado_k5` e contagem de arestas reversas) e `cobertura_nlu_v7.py` (com cobertura para `dev_interno`, `dev_calibracao` e `holdout_externo`).

## O que não foi entregue nesta etapa

- Corpus v7, reanotação semântica dos negativos ou reserva confirmatória.
- Treino NorBERTo real, métricas v7 ou promoção de checkpoint.
- Protocolo amostral final K5/custódia de E5.
- DAG executor, SQL, novos provedores, frontend ou mudança REST/SSE.

Roteamento HTTP, confirmação assinada e fast path documental permanecem
inalterados. Próxima etapa do plano: E2, auditoria e construção/revisão do corpus.
