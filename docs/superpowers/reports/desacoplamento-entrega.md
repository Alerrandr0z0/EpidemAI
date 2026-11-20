# Desacoplamento: primeiro incremento com confirmação

Estado: implementação e testes concluídos, com commits por etapa; sem implantação.
Não é uma declaração de neutralidade completa de todo o repositório.

**Etapa seguinte concluída:** [validação com LLM real e fonte local configurada](desacoplamento-validacao-local-real.md),
com 53 verificações. Não confundir fonte local sem mock com dados de produção
homologados. Os resultados abaixo preservam a primeira rodada de entrega.

## Decisões e comportamento

- A prova real do modelo descartou restrições em 8/16 casos. O usuário
  autorizou confirmação explícita em vez de execução automática.
- EpidemAI não consulta o snapshot SRAG no caminho HTTP. Operações vêm de
  catálogo confiável mantido pelo provedor, escolhido no deployment.
- Propor não chama o provedor. Confirmar valida o plano assinado, sem nova
  inferência, herança de argumentos ou fallback para SQL/Bi-Encoder.
- A proposta mostra o `recorte_publico`, inclusive restrições fixas, além
  dos argumentos. A confirmação é do escopo mostrado, não uma garantia de
  fidelidade da interpretação à pergunta original.
- O resultado é formatado deterministicamente. Corte, completude e avisos
  declarados são validados e preservados; ausência no contrato não é
  atribuída falsamente à resposta da fonte.
- Tokens não são persistidos pelo chat. Expiração, nova pergunta, recarga e
  consumo desabilitam propostas; erro de confirmação não replaneja pelo retry.
- A fábrica NLU permanece offline e independente do parser. O RAG não importa
  estado/contratos analíticos; a continuidade lexical é genérica.

Revisão encontrou e corrigiu: restrições fixas invisíveis, perda de metadados,
retry sem token, leitura dupla/ilimitada do catálogo e divergência entre
OpenAPI e validação de imagem com confirmação.

## Verificação final

Ambientes existentes, sem instalar dependências ou alterar o lock.

### EpidemAI — Python 3.12.13

```bash
export UV_PROJECT_ENVIRONMENT=/tmp/opencode/epidemai-py312
export UV_NO_SYNC=1
make lint
make arquitetura
make format-check
make type-check
make verificar-testes
make audit
PYTHONPATH=src:experiments /tmp/opencode/epidemai-py312/bin/python -m pytest -q
uv build --offline
```

Todos exit 0. Suíte: **1603 passed, 1 xfailed**, 108,68 s.
Quatro contratos de arquitetura preservados. Wheel e sdist gerados.
Audit: nenhuma vulnerabilidade conhecida; pacote local e wheels CPU
torch/torchvision continuam com as exclusões de identificabilidade reportadas.

Logs: `/tmp/opencode/desacoplamento-final-*.log`.

### Gate auditado

O gate textual impedia as migrações de testes para o contrato novo. Com
autorização explícita do usuário, foi acrescentado um
[manifesto de migrações](desacoplamento-migracoes-testes.json):

- somente três arquivos revisados;
- commit original e SHA-256 dos bytes originais/aprovados;
- qualquer edição futura, baseline divergente, path inválido ou remoção em
  outro arquivo continua falhando;
- o próprio gate não recebe exceção.

Esse registro é específico da revisão contra a baseline fixada. Após
consolidar a migração na branch-base, revisar/retirar o registro transitório;
não trocar hashes automaticamente para fazer o gate passar.

### SRAGBack — Python 3.14.10

```bash
PYTHONPATH=src .venv/bin/python -m pytest \
  tests/unit/test_epidemai_capacidade.py \
  tests/unit/test_summary_availability.py tests/unit/test_core.py \
  tests/unit/teste_influenza_filters.py tests/unit/test_rag_service.py \
  tests/integration/test_chat.py tests/integration/test_api.py -q
```

Exit 0: **142 passed**, 0,78 s. Escopo afetado, não suíte integral do provedor.
O catálogo fica em `integrations/epidemai-contagem.json`; o proxy encaminha a
confirmação opacamente. Falhas de disponibilidade não viram zero.

### SRAGFront

```bash
npm run typecheck
npm run test:unit
npm run build
git diff --check
```

Todos exit 0: **173 passed**, 16 arquivos. Avisos não bloqueantes:
configuração `esbuild`/`oxc` depreciada e Browserslist desatualizado.
Não houve instalação/upgrade de dependências para ocultá-los.

### Navegador

`node /tmp/opencode/epidemai-smoke-ui-run.cjs`: exit 0.
Chromium em cache, build atual e respostas sintéticas; não backend real.

- Desktop 1440×900 e mobile 390×844, sem overflow horizontal.
- Fonte, restrições fixas e argumentos legíveis; foco de teclado visível.
- Nenhuma confirmação antes do clique; botão consumido desabilitado,
  token ausente do armazenamento.
- Falha 503 sintética mostra recuperação sem repetição genérica.
- Sem `pageerrors`. Console/rede registraram somente o 503 deliberado,
  em cada viewport:
  `Failed to load resource: the server responded with a status of 503 (Service Unavailable)`.
- Navegador desconectado, preview encerrado por SIGTERM, porta inacessível.

Artefatos inspecionados: `/tmp/opencode/epidemai-smoke-ui/relatorio.json`,
`desktop-proposta.png`, `desktop-resultado.png`, `mobile-proposta.png`.
No mobile, o cartão longo exige rolagem; não houve truncamento horizontal.

### Cadeia HTTP entre processos

```bash
/home/alerrandro/Projects/PET-SRAG/SRAGBack/.venv/bin/python \
  /tmp/opencode/desacoplamento-http-smoke/run.py
```

Exit 0: **37 assertions**, SRAG Python 3.14.10 e EpidemAI Python 3.12.13.
Os dois servidores usaram portas temporárias de loopback, routers/proxy reais,
planejador fake e fonte exclusivamente sintética; startup/warmup desligados.
Não é uma medição de qualidade/latência do modelo.

- Propostas REST/SSE: zero consultas `summary`.
- Confirmação: uma consulta, nenhuma nova inferência; total conhecido 2024 = 2.
- Tokens malformados/expirados: zero consultas e zero replanejamento.
- Fonte/cache indisponíveis: 503 upstream, sem falso zero.
- Zero legítimo de 2023 preservado; resultados REST/SSE equivalentes.
- Contadores: cinco consultas `summary`, três planejamentos fake,
  zero chamadas ao pipeline documental.
- Processos encerrados e portas verificadas fechadas após a execução.

Relatório: `/tmp/opencode/desacoplamento-http-smoke/relatorio.json`.
Não foram persistidos tokens ou respostas brutas.

## Limites e próximos escopos

- Apenas a primeira contagem externa é oferecida. Não há paridade com
  letalidade, taxas, rankings, séries, outros filtros ou histórico analítico.
- Módulos SQL/`QuerySpec` históricos continuam para caracterização standalone,
  fora da API. Não foram movidos em bloco nem datasets removidos.
- Persistem âncoras clínicas/instruções documentais e configuração histórica;
  retirar os bancos do fluxo não equivale a eliminar toda especialização.
- PET-SAUDE está **fora do escopo atual** e não deve ser modificado.
  O estudo anterior identificou que `GET /api/notifications/count` retorna
  `SuccessResponseDTO<Long>`, isto é, `{"message":"success","data":123}`.
  `campo_resultado="data"` é estruturalmente suportado. A barreira real deste
  piloto é a autenticação JWT/delegação de identidade, não o envelope.
  Nenhuma integração PET foi ativada ou credencial transferida ao prompt.
- Sem smoke com dados de produção, implantação, push ou promessa de
  generalização semântica do modelo.

## Commits das etapas

Por orientação do usuário, cada etapa concluída e verificada deve ser
registrada em commit, sem acumular todas as entregas ao final.

| Repositório | Commit | Etapa |
|---|---|---|
| EpidemAI | `e8571f6` | Fábrica NLU isolada |
| EpidemAI | `5a598cb` | Contratos externos e confirmação assinada |
| EpidemAI | `2ad712f` | Migração HTTP/RAG e auditoria dos testes |
| SRAGBack | `2641d95` | Indisponibilidade distinta de zero |
| SRAGBack | `5855863` | Proxy de confirmação e catálogo do provedor |
| SRAGFront | `f49d554` | Confirmação explícita no chat |

Documentação e instruções de entrega são registradas no commit seguinte.
Apresentação, seus geradores e arquivos locais de ferramentas não fazem
parte desses commits. Não houve alteração no repositório PET-SAUDE.
