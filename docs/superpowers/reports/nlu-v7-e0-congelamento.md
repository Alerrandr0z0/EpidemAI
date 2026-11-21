# NLU v7 — E0: congelamento e reconciliação

## Veredito

**E0 concluída com limitações históricas declaradas.** Guia, fontes e desenho
congelados para E1/E2. Nenhum treino, contrato K5 ou corpus v7 foi implementado.
Nenhuma reserva foi aberta para esta investigação; não houve recalibração,
reavaliação confirmatória, alteração v6 ou integração de outro serviço.

O baseline v6 disponível continua sendo evidência histórica, mas não permite
afirmar uma cadeia única, integralmente reconciliada, da calibração original
até os limiares registrados no resumo/protocolo.

## Entregáveis

Diretório [`v7/`](../../../data/dataset_analitico/nlu_unificado/v7/):

- [`guia_anotacao.md`](../../../data/dataset_analitico/nlu_unificado/v7/guia_anotacao.md):
  decisões K5, fronteiras, spans, dependências e revisão.
- [`fontes.json`](../../../data/dataset_analitico/nlu_unificado/v7/fontes.json):
  cinco PDFs/quatro Markdown, hashes, páginas e evidência editorial.
- [`desenho_experimental.md`](../../../data/dataset_analitico/nlu_unificado/v7/desenho_experimental.md)
  e [JSON](../../../data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json):
  partições, metas, seleção, orçamento e referência executável da perda.
- [`casos_perda_seletiva.json`](../../../data/dataset_analitico/nlu_unificado/v7/casos_perda_seletiva.json):
  16 casos abstratos para conformidade do avaliador em E1; não são corpus.
- [`congelamento_e0.json`](../../../data/dataset_analitico/nlu_unificado/v7/congelamento_e0.json):
  hashes das especificações e deste relatório; não é manifesto de exemplos.

## 1. Fontes locais

PDFs examinados diretamente, não somente pelos nomes:

| Documento | Identidade editorial | Páginas físicas | Markdown |
|---|---|---:|---|
| GVS volume 1 | 6ª edição revisada, 2024 | 456 | presente |
| GVS volume 2 | 6ª edição revisada, 2024 | 560 | presente |
| GVS volume 3 | 6ª edição revisada, 2024 | 238 | presente |
| Vigilância integrada Covid-19/influenza/outros vírus | 1ª edição, 2024 | 148 | presente |
| Dicionário SIVEP-Gripe/SRAG hospitalizada | edição/ano não demonstrados | 28 | ausente |

As 146 páginas bibliográficas do guia integrado não são as 148 posições físicas
do PDF. O intervalo “2019 a 2025” do nome do dicionário não certifica edição,
vigência ou cobertura temporal.
`fontes.json` contém tamanhos/SHA-256, trechos de 11 evidências PDF e oito
faixas Markdown verificáveis. Alinhamento é **parcial/editorial**: não certifica
tabelas, doses, completude da conversão ou correspondência página a página.

## 2. Grade v6 de 54 versus 56 candidatos

Fontes:

- Projeto: `data/dataset_analitico/nlu_unificado/v6/config_treino.json`.
- Colab: `/home/alerrandro/opencode-auditoria-nlu/colab_v6_f3/`,
  `configs/config_v6_s42.json`, configurações das outras sementes e pacotes.
- Run: `resultados/v6_s42/{v6_s42.log,status.json,metricas.json,melhor_fp16.pt}`.

Grade Colab = produto:

```text
bio ∈ {0.45, 0.55, 0.65}
decisao ∈ {0.4, 0.5, 0.6}
dependencia ∈ {0.45, 0.55, 0.65}
margem_dependencia ∈ {0.05, 0.1}
3 × 3 × 3 × 2 = 54
```

No comparativo chave a chave das configurações s42, a única diferença é
`candidatos_limiares`. O projeto acrescenta, ao final:

```json
[
  {"bio": 0.5, "decisao": 0.5, "dependencia": 0.5, "margem_dependencia": 0.05},
  {"bio": 0.5, "decisao": 0.5, "dependencia": 0.5, "margem_dependencia": 0.1}
]
```

Interseção = 54; projeto−Colab = 2; Colab−projeto = zero.
Log e configuração embutida do checkpoint corroboram 54 candidatos no treino.

## 3. Limiares: divergência comprovada, origem posterior não demonstrada

| Artefato | bio / decisão / dependência / margem |
|---|---|
| Checkpoint, log/status/métricas do treino | 0.45 / 0.6 / 0.45 / 0.1 |
| `resumo_run.json`, diagnósticos e protocolo confirmatório atual | 0.5 / 0.5 / 0.5 / 0.05 |

O segundo conjunto não pertence à grade de 54, mas pertence à de 56.
O `run_v6.py` arquivado verifica igualdade entre resumo e checkpoint;
portanto os arquivos atuais não documentam uma única passagem coerente desse
driver sem outra etapa/intervenção.

**Limite importante:** o avaliador atual
`experiments/dataset_analitico/avaliar_nlu_cli.py` lê os limiares do protocolo e
os passa explicitamente à inferência (`_limiares_de_chamada`,
`prever_com_confianca`). É possível avaliar pesos com limiares externos distintos.
Logo a divergência **não prova, sozinha, execução incorreta da avaliação**.
O que falta é evidência suficiente da seleção/origem do limiar posterior e
de sua cronologia frente aos conjuntos de avaliação.

Mtimes e timestamps dos artefatos não fecham uma cronologia única nem provam
quando ocorreu seleção estatística. Não atribuir intenção, fraude ou validade
confirmatória adicional a esses horários. Não “corrigir” os arquivos v6 agora.

Consequência E1/E3: distinguir limiares da seleção de época dos limiares efetivos
da calibração final; armazenar ambos com origem, hashes e conjunto permitido.
Override explícito e rastreável é diferente de substituição silenciosa.

## 4. Revisão de desenvolvimento externo

Conferência por IDs dos manifestos e registros, sem examinar perguntas:

| Conjunto | IDs | Com registro | Sem registro neste arquivo |
|---|---:|---:|---:|
| dev_selecao | 150 | 90 | 60 |
| dev_extra_holdout | 150 | 90 | 60 |
| união dev_extra | 300 | 180 | 120 |

Metades disjuntas e união exata; 180 revisões únicas, sem IDs externos, duplicatas
ou digest ausente; 25 desacordos registrados.
As únicas chaves do registro externo são `id`, `desacordo`, `anotacao_sha256`,
`revisor`: não há declaração de tipo IA/humano, modelo ou leitura cega.
O nome “revisor-cego” não substitui metadado de procedimento.
“Sem registro” significa **não comprovado por esse arquivo**, não prova de que
uma revisão nunca aconteceu.

O arquivo separado `revisoes.json` contém 3.640 registros, correspondentes
a 3.440 treino + 200 desenvolvimento interno, sem sobreposição com os 180
externos; declara IA/leitura cega e registra 561 desacordos. Não usar essa
declaração para preencher metadados ausentes de outro conjunto.

## 5. Impressões digitais conferidas

| Arquivo | SHA-256 dos bytes |
|---|---|
| config projeto v6 | `76f3b6e4ee19cef9cdee27ebb1acdc8339ed795a97fc17d61f1878bc64842b8d` |
| config Colab s42 | `67085f38d3c31c5b8bfc19269d017eea585868a71a6178f32052c2b9d8ac4844` |
| resumo run s42 | `36a15388d7bfed3da61c12d7114bbd0796bdb85a5133338d8532935089bdfcff` |
| checkpoint avaliado | `c39f093c528a5d6090a9d68c87aba98fd84a1e0d9828d673b5675da15c5f8a98` |
| revisões treino/dev | `02d05028e6caf34ae2d2405bd1dcef01742fbbec7128e6573bcd2dfc36831568` |
| revisões externas | `d53ff3be3449ae72d2e3bc6ea0268adcd69e9e7874758b666457a05a2106b10f` |
| protocolo v6 | `bd490b9dbf5e9bf5dd4058ea908f730dfbcb124aa6aedecba59dcd27aa87554a` |
| resultado v6 | `7ceba530894d588b7e2b501fb849da10e0cad02505a35598f80647e35bc797a2` |

Hashes são integridade, não autenticação da origem ou prova do momento de
seleção. Não foram usados como atestado de revisão clínica.

## 6. Desenho v7 congelado (emenda E0.2) e verificações

- K5 preserva índices K4; `documental` acrescentado na posição 4.
- 5.450 perguntas planejadas (4.000 treino + 150 dev interno + 150 dev calibração
  + 150 holdout + 1.000 reserva), todas representáveis (`globais = 0`).
- Cotas equilibradas: 800 índices por decisão no treino, 30 em cada dev/holdout
  e 200 na reserva confirmatória; distribuição 20/30/30/20% de 1/2/3/4
  componentes e metas explícitas de topologias convergentes/divergentes aplicadas
  em todas as partições.
- Ontologia epidemiológica restaurada (`fora_escopo` para fora de domínio, ato
  clínico individual, nexo causal e escrita; `nao_respondível` para população
  oculta/variável ausente/PII/certeza futura; proibição de charadas aritméticas
  e migração direta `v6_treino_migrado_k5` do estoque saneado v6).
- Invariância obrigatória com `canon_trecho_nlu.py` (`trecho_saneado_v6`,
  incluindo preâmbulos `1c` e sintagmas-ponte no gap `O`).
- Aceitação NLU distinta de atendimento e de execução.
- Perda estrita trata documental/analítico, arestas extras/ausentes e insumos
  com decisão incorreta. A taxa histórica 35/452 não é comparação direta.
- Zero aceitas → risco indefinido (`null`), política inelegível.
- CPU alvo i5-12450H; metas p50/p95 são alvos a medir.
- 3 sementes pré-registradas, máximo 15 épocas/120 min por run, seis horas
  acumuladas, sem gasto automático autorizado ou GPU selecionada.

Python 3.12.13 (instalado e usado para JSON/hash/validação) está em
`~/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12`.
A `.venv` preexistente usa Python 3.13.15; foi usada **somente para inspeção
de metadados do checkpoint** com `torch.load(map_location="cpu", weights_only=True)`.
Não se afirma execução da suíte/training em Python 3.12 por meio dessa `.venv`.
O antigo `/tmp/opencode/epidemai-py312` não existe mais. Nenhum ambiente foi
recriado, nenhuma dependência instalada. Não há `nvidia-smi` no PATH; isso não
é prova absoluta de ausência de GPU, mas não há ambiente GPU validado para E3.

Comandos/checagens de E0, com conclusão somente após execução:

1. `pdfinfo`/`pdftotext` nos PDFs listados em `fontes.json`.
2. Python 3.12: tamanhos/hashes, trechos editoriais e aritmética das partições.
3. Python 3.12: configuração 54/56 e revisão por IDs de manifestos permitidos.
4. `.venv/bin/python`: leitura CPU `weights_only=True` do checkpoint para
   `config`, `limiares`, `hashes`; sem inferência ou reserva.
5. Python 3.12: executar o bloco normativo da perda contra os 16 casos,
   conferir agregação condicionado à aceitação e zero denominador.
6. Links locais, Markdown/JSON, diff de integridade e escopo dos arquivos.

Os resultados e exits efetivos do fechamento estão registrados abaixo, sem
substituir testes K5: o runtime e seu avaliador ainda serão alterados em E1.

### Fechamento de verificação

Executado com Python 3.12.13:

```bash
~/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12 \
  /tmp/opencode/verificar_e0_nlu_v7.py
git diff --check
```

Ambos com **exit 0**. O verificador temporário confirmou nove caminhos/tamanhos/
hashes, cinco contagens de páginas, onze trechos PDF, oito faixas Markdown,
aritmética das 5.450 perguntas planejadas e 16 casos da referência executável.
Nesses casos abstratos há 14 aceitos, oito alertas e dez cadeias erradas entre
aceitos; não são métricas de modelo. Zero aceitos resulta em `null`.
Também confirmou revisão 90+90, diferença exata de grade, links, cercas Markdown
e ausência de diff em código, dependências, testes e v6.

O script é suporte temporário de inspeção, não uma ferramenta instalada ou
dependência permanente do projeto. As entradas e a referência estão versionadas
para reconstituir as checagens; a integração do avaliador K5 pertence a E1.
Não foi executada suíte de código por não haver mudança no runtime ou nos testes.

Revisão independente do desenho: **sem bloqueadores E0**. Confirmou quotas,
aceitação versus execução, perda K5, custódia e gates; não substitui a verificação
de hashes realizada pelo responsável final. Conformidade do avaliador real com
offsets/Unicode continua explicitamente pendente em E1.

## Próximo passo

E1: contrato e treino K5 mantendo regressão K4. Não expandir fast path, DAG
runtime, SQL ou integração PET-SAUDE. GPU e reserva só nos gates posteriores.
