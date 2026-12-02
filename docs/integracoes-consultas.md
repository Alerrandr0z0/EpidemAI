# Consultas externas com confirmação

## Fronteira

O provedor é responsável pelo significado dos indicadores, autorização,
consulta e qualidade dos dados. O EpidemAI interpreta, propõe e apresenta o
resultado recebido. Não abre o banco analítico do provedor, não calcula taxas
ausentes e não executa SQL como fallback.

Este incremento suporta **uma leitura GET por confirmação**, com parâmetros
escalares obrigatórios e resultado inteiro não negativo em campo de primeiro
nível. Não oferece DAG, comparação, séries, fórmulas, descoberta dinâmica ou
delegação de identidade. O índice SQLite documental do RAG permanece local.

## Configuração

O proprietário do provedor mantém o catálogo. O deployment entrega uma cópia
confiável ao processo e informa seu caminho:

```bash
export EPIDEMAI_CAPACIDADES=/caminho/absoluto/capacidades.json
make subir
```

Não há caminho padrão para um repositório vizinho. Sem essa variável, o
catálogo é vazio. Mudança do arquivo invalida as propostas anteriores.
Em Docker, montar o arquivo e configurar a variável no container; a URL deve
ser alcançável **pelo processo EpidemAI**, não necessariamente pelo host.

Exemplo sintético, sem dependência de SRAG:

```json
{
  "operacoes": [{
    "id": "livros_publicados",
    "descricao": "Total de livros publicados em um único ano civil.",
    "recorte_publico": "Todos os livros do acervo da biblioteca; sem recortes por autor, gênero ou idioma. O parâmetro ano usa o ano civil de publicação.",
    "url": "http://127.0.0.1:9000/contagem",
    "parametros": {
      "ano": {"tipo": "inteiro", "nome_http": "year", "minimo": 1900, "maximo": 2030}
    },
    "fixos": {},
    "campo_resultado": "total",
    "rotulo": "Livros publicados",
    "unidade": "livros",
    "fonte": "Biblioteca de demonstração"
  }]
}
```

O SRAGBack mantém seu exemplo em `integrations/epidemai-contagem.json`:
`GET /api/summary`, `ano → years`, `base=notificados`, resultado `total`.
Seu acervo inclui registros relacionados a Mossoró pelo município de
notificação **ou** residência; não é uma contagem exclusivamente de residentes.
O ano epidemiológico se refere a `DT_SIN_PRI`. Essas regras pertencem ao
provedor e aparecem no `recorte_publico`, não no código do EpidemAI.

`recorte_publico` é obrigatório: descreve população, território, base fixa e
semântica temporal que o usuário precisa conhecer para confirmar. `fixos`
e `nome_http` são controles técnicos de transporte, não parâmetros livres
do modelo. O catálogo inteiro, incluindo URL e recorte público, participa
da assinatura das propostas.

## Roteamento documental transitório

Definições sem histórico nas formas completas `O que é X[?]` e `Defina X[.]`,
com `X` de uma palavra alfabética, seguem diretamente para RAG, sem chamar
o Gemma para planejar. Isso independe de haver catálogo de dados.
O Gemma ainda pode ser usado pelo RAG para gerar a resposta documental.
Outras formulações continuam no planejador; não reconhecer uma pergunta
nessa sintaxe não a classifica automaticamente como dados.

A NLU v6 foi avaliada offline e não dispõe de rótulo documental; não foi
promovida a roteador por remapeamento de `fora_escopo`.
[Avaliação e limites da primeira fatia](superpowers/reports/roteamento-documental-primeira-fatia.md).

## Dois pedidos para dados, nenhuma reinterpretação na confirmação

1. `POST /perguntar` ou `/perguntar-stream` recebe a pergunta normalmente.
2. Uma consulta proposta retorna `selo=SEM_RESPOSTA`, `rota=CONFIRMAR` e
   `proposta_consulta`, contendo token, fonte, operação, descrição,
   restrições fixas, argumentos, indicador, unidade e validade.
3. O cliente mostra esse escopo e aguarda uma ação explícita. **Não confirmar
   automaticamente** com base na pergunta ou em resposta do modelo.
4. A confirmação usa o mesmo endpoint:

```json
{
  "mensagem": "Confirmar consulta",
  "historico": [],
  "confirmacao_consulta": "<token recebido na proposta>"
}
```

Não enviar imagem junto da confirmação. O servidor ignora a mensagem e o
histórico para determinar seus argumentos: executa somente o plano assinado.
Uma pergunta nova ou a tentativa de modificar o recorte exige outra proposta.
No chat SRAG, o proxy apenas encaminha o token; não o interpreta.

O token dura 300 segundos, usa HMAC-SHA256 e segredo efêmero por configuração
do serviço. Reinício/mudança da configuração invalida propostas. Leituras
podem ser reapresentadas durante a validade; não há semântica de uso único.
Manter um worker como na configuração local atual: workers independentes
não compartilham esse segredo. O token não é credencial de acesso ao provedor.
Não persistir tokens no histórico, armazenamento do navegador ou logs.

## Resultado e falhas

A resposta confirmada usa `DADO_PARCIAL`, `resultado_consulta` e texto
determinístico com valor, unidade, fonte, restrições e parâmetros. Não há
segunda chamada ao LLM para sintetizar ou alterar o resultado.
REST e SSE usam o mesmo serviço; no SSE, o evento `fim` carrega o envelope.
Planejamento/consulta terminam antes dos headers: `inicio` não mede o início
da chamada ao provedor e não garante baixa latência.

O provedor pode declarar `campos_qualidade`, mapeando somente `corte`,
`completude` e `avisos` a campos simples da resposta. Valores são validados
e preservados em `resultado_consulta.qualidade`; outros campos não são
repassados indiscriminadamente. Ausência no contrato é distinguida de
ausência na resposta. O selo não é elevado automaticamente por esses campos.

Zero inteiro é um resultado válido. Campo ausente, `null`, booleano ou
negativo **não** vira zero; é erro de contrato. Respostas negadas, timeout,
indisponibilidade ou cache degradado não acionam SQL local nem uma resposta
RAG numérica substituta. Propostas/falhas não são contagens executadas.

Catálogo: até 256 KiB. Corpo HTTP: até 128 KiB. Timeout HTTP: 10 s,
redirects desabilitados. Esses limites não substituem autorização, controle
de tráfego ou uma política completa de divulgação do provedor.
O piloto usa operação pública, loopback e destinos de configuração confiável;
não expor publicamente sem um desenho de segurança próprio.

## Cobertura e limites demonstrados

- O modelo local descartou restrições em 8/16 casos da
  [prova real](superpowers/reports/desacoplamento-planejador-real.json).
  A confirmação foi autorizada para tornar o escopo explícito, não porque
  a interpretação passou a preservar todos os filtros.
- Não há paridade com as consultas SQL anteriores: letalidade, rankings,
  taxas, recortes adicionais, múltiplos anos e herança elíptica não estão
  implementados pelo catálogo inicial. Não reintroduzir o legado como fallback.
- O RAG foi separado do parser/estado analítico. Ainda existem âncoras clínicas
  em `retrieval.py`, instruções documentais e módulos históricos específicos;
  este incremento não comprova neutralidade completa de todo o repositório.
- PET-SAUDE está fora do escopo: não modificar o repositório nem implementar
  sua integração sem nova autorização. O estudo anterior de
  `/api/notifications/count` não constitui uma integração ativa.

Testes offline principais: `test_consultas_externas.py`,
`test_confirmacao_consulta.py`, `test_api_consultas_externas.py`,
`test_escopo_consultas.py`, `test_planejador_encoder.py`,
`test_fabrica_nlu.py` e `test_pipeline_independente.py`.

## Metadados opcionais do catálogo, `PlanejadorEncoder` e rota `NAO_RESPONDIVEL`

- `Parametro` aceita `descricao` opcional; `Operacao` aceita `metricas_suportadas`, `dimensoes_suportadas`, `escopo_fixo_aceito`, `granularidade_temporal`, `granularidade_geografica`, `permite_comparacao` e `permite_serie` (todos cobertos pela assinatura HMAC).
- `PlanejadorEncoder` (`src/epidemai/consultas/planejador_encoder.py`) executa seleção de operação e extração de argumentos 100% em encoders CPU (zero chamadas ao LLM no binding), protegido pelo `Scope-Faithfulness Gate` (`src/epidemai/consultas/escopo.py`).
- Pedidos analíticos com catálogo vazio ou com recortes/métricas fora do catálogo retornam `selo=SEM_RESPOSTA`, `rota=NAO_RESPONDIVEL` (`motivo=catalog_empty` ou `unsupported_by_catalog`), sem token assinável.
