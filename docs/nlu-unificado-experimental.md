# NLU unificado — uso experimental

**Execução e pendências:** `docs/superpowers/plans/2026-11-10-plano-unico-nlu-kaggle-avaliacao.md`. Este documento explica as interfaces; não substitui o plano nem demonstra treino conjunto realizado. Os limites de “fora da entrega” abaixo pertencem à entrega anterior de infraestrutura: dados, treino e avaliação são agora o trabalho pendente explícito do plano único.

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
previsao = prever_entrada(
    modelo, EntradaNLU(pergunta=texto, historico=[]), tokenizer,
    limite=512, orcamento_tokens=2048, limiares=limiares_congelados,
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
  "orcamento_tokens": 2048,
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

Obter os hashes esperados de um registro confiável anterior, não recalculá-los para aceitar corrupção. A saída deve estar vazia ou não existir. O CLI executável só treina sem `--preflight` e com `--autorizacao-treino SIM`; GPU exige ainda `--autoriza-gpu`. **Nenhuma dessas execuções reais foi autorizada/realizada nesta entrega.**

### Ponte offline do pacote Kaggle — protótipo local

`preparar_pacote_nlu` empacota caminhos explícitos de treino/dev e modelo; `kaggle_unificado.ipynb` exige `NLU_PACOTE` e `NLU_INVENTARIO_SHA256` obtido de registro confiável externo. Antes de importar a ponte do pacote, o notebook confere inventário e arquivos. A ponte copia os mesmos bytes conferidos para um diretório de trabalho novo, marca os arquivos copiados como somente leitura e cria uma configuração derivada apontando para a cópia local do modelo; código, dados e manifestos usados pelo comando também vêm da cópia. Ela registra hashes da configuração original/derivada, inventário, tokenizer e `safetensors`, e prepara ambiente `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`. O notebook **executa apenas preflight**; `preparar_execucao_offline` não executa comandos. Ela só devolve um comando de treino quando recebe autorização explícita para treino e GPU, mas isso não constitui autorização para enviá-lo ou executá-lo.

Os testes usam arquivos de modelo fictícios: verificam a ponte de argumentos e a detecção de adulteração, não o carregamento do DeBERTinha real. Um inventário local não autentica origem dos pesos, versão do tokenizer ou custódia; permissões somente de leitura tampouco impedem alteração por processos com privilégios ou pelo próprio proprietário. A implementação mantém os bytes verificados em memória antes de copiá-los, portanto seu custo de memória e espaço ainda deve ser medido com o pacote real. Antes de treinar é necessário demonstrar isolamento/imutabilidade adequados, revisão/modelo offline corretos, mounts e dependências reais, além de registrar autorização e orçamento. O notebook atual não substitui essa integração.

Treino usa supervisão ouro; validação faz inferência em duas passagens sem spans ouro. Melhor época minimiza a loss substituta de desenvolvimento descrita no protocolo. Após restaurar essa época, calibram-se os limiares na grade registrada, priorizando menor execução indevida, cadeia estrutural exata e cobertura.

Artefatos: `ultimo.pt`, `melhor.pt` e `metricas.json`. O melhor checkpoint contém encoder/cabeças, otimizador, configuração, hashes, RNG, versões e limiares. Checkpoints PyTorch são artefatos confiáveis locais; não carregar pickle de origem desconhecida. Não se promete retomada bit a bit ou determinismo entre hardware/versões.

## Revisão por IA e avaliação

`validar_revisoes(..., modo="ia_exploratoria")` exige identidade/modelo do revisor, leitura cega, decisão IA e digest da anotação completa; retorna `exploratorios`. IDs duplicados são recusados; famílias repetidas são recusadas na amostra primária, mas podem ter variantes na mesma partição do corpus. Desacordo IA exige `resolucao`, `modelo_adjudicador` e três identificadores distintos em `contexto_autor`, `contexto_revisor`, `contexto_adjudicador`, além do terceiro responsável. Não retorna aprovação humana para revisão IA. Esses campos são evidências registradas, não prova automática de independência/correção. Não inventar sessões ou revisões.

No modo `finalidade="corpus"`, `tipo_revisor` deve declarar explicitamente `ia` ou `humano`; ausência não vira aprovação humana implícita. Identidades e contextos iguais após remover espaços externos não contam como distintos. O validador de lote também exclui das listas liberadas itens com erro ou fonte pendente. Isso não verifica se identidades e fontes declaradas correspondem a revisão real.

`avaliar_pedidos` associa pares na ordem fornecida e exige a mesma entrada. Spans são associados por fonte/início/fim exatos; IDs dos componentes são locais. Omissões não desaparecem do recall. Cadeia exata nessa função é **estrutural**, não qualidade de texto final.

`avaliar_indices` separa o primeiro componente em ordem textual da cadeia: uma dependência omitida pode acertar o primário e errar a cadeia. Predição `None` representa falha técnica e permanece no denominador; um esclarecimento global sem índice fica somente na análise secundária. `avaliar_indices_estratificados` liga esses registros ao protótipo de amostra finita, exigindo as famílias efetivamente sorteadas e sua classe pré-registrada. Ambas são interfaces locais ainda testadas com fixtures: não autenticam modelo ou custódia, não validam semanticamente rótulos e não autorizam inferência sobre usuários reais. O método finito permanece provisório até existir catálogo confirmatório e protocolo congelados.

`avaliar_nlu_cli.verificar_congelamento` é um pré-verificador parcial: exige hash externo do protocolo e verifica limiares, configuração, tokenizer, código e bytes do checkpoint antes de ler o manifesto. A versão de protocolo `1.1.0` exige adicionalmente `modelo_config`, `tokenizer_config` e `special_tokens_map`, além do `tokenizer` principal; `1.0.0` permanece somente para compatibilidade de fixtures e é identificado como snapshot incompleto. Devolve os bytes verificados em `_snapshots`, sem desserializar pesos. A presença desses quatro arquivos corresponde ao snapshot DeBERTinha usado no diagnóstico, mas não prova que sejam suficientes para outro modelo nem que o conteúdo seja válido. Um avaliador futuro precisa consumir os snapshots e comprovar custódia; o hash externo não comprova por si mesmo a origem ou a segregação. Ainda não há CLI de avaliação final nem resultado confirmatório.

`avaliar_fixtures_congelado` integra esse preflight ao matching usando um preditor injetado: lê e reconfere dados após o congelamento, rejeita metadados ou famílias primárias duplicadas antes da inferência e fornece ao preditor apenas entrada, limiares e snapshots de modelo, sem gabarito ou manifesto. Falhas de predição permanecem no denominador. **É uma interface para fixtures:** não prova que o preditor injetado corresponda ao código verificado, não carrega o modelo real nem comprova custódia; não usar como avaliação confirmatória.

Para fixtures, o protocolo `1.2.0` acrescenta um catálogo com hash e um desenho com plano, semente e IDs secundários. Antes de chamar o preditor, exige que famílias e classes primárias correspondam exatamente ao sorteio e que os esclarecimentos globais correspondam aos IDs secundários pré-declarados. Catálogo, manifesto e desenho não são entregues ao preditor. Um intervalo matemático desse protótipo **não comprova** que o catálogo represente uma população útil ou que o preditor/custódia sejam independentes; o método definitivo continua pendente de congelamento.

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

Gerador de corpus G, corpus de milhares de famílias, piloto real, treino do DeBERTinha, adjudicação humana, confirmação estatística, SQL e integração de produção. Reservas históricas ficam intocadas. A ausência dessas operações não deve ser apresentada como desempenho demonstrado.
