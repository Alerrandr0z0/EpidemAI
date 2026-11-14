# Design Doc — Qualidade, Integridade da Avaliação e Ferramental Moderno

**Data:** 2026-11-03  
**Status:** Aprovado  
**Branch:** `feat/empacotamento-contexto`

## 1. Contexto e Motivação
Durante a finalização das correções da branch `feat/empacotamento-contexto`, foi constatado que:
1. A avaliação independente de evidência foi inadvertidamente afrouxada ao aceitar paráfrases genéricas ("grupos prioritários" como substituto da faixa infantil de 6 meses a menores de 6 anos, e definições conceituais genéricas substituindo o critério temporal de 4 semanas de pós-covid). É imperativo restaurar a integridade estrita da avaliação para que lacunas clínicas reais não sejam mascaradas.
2. O ferramental do repositório ainda depende de referências hardcoded a ambientes específicos (`~/rvenv/bin/python` no Makefile), e dependências diretas de produção e exportação (como `openvino` e `beautifulsoup4`) não estavam declaradas explicitamente no `pyproject.toml`.
3. Não há verificação automática de lint, estilo e análise estática configurada de forma reproduzível (ex: `ruff`, `pip-audit`), nem testes de propriedades (Hypothesis) para proteger invariantes do `CitationGuard` contra valores clínicos adversariais.
4. Otimizações de runtime no OpenVINO (como o hint `LATENCY` e cache de modelo) devem ser avaliadas com metodologia de medição controlada, sem presumir ganhos percentuais sem evidência empírica repetida.

## 2. Metas (Goals), Não-Metas (Non-Goals) e Anti-Metas (Anti-Goals)

### Metas (Goals)
- **G1 (Integridade de Avaliação):** Exigir critérios clínicos essenciais estritos na avaliação por spans (tempo, faixas etárias, patologias) em `avaliacao_evidencia_v1.json`, documentando com clareza as lacunas remanescentes sem artificialismo.
- **G2 (Reprodutibilidade do Ferramental):** Padronizar `pyproject.toml` e `Makefile` em torno de `uv` (`uv run`, `uv sync`), declarando dependências diretas e extras necessários.
- **G3 (Qualidade e Linting Moderno):** Integrar `ruff` (linter + format) com regras de segurança e performance, e `pip-audit` para checagem de vulnerabilidades em dependências.
- **G4 (Testes de Propriedades e Invariantes):** Adicionar testes com `hypothesis` para estressar o `CitationGuard` e garantir que números de qualquer formato com unidades clínicas nunca sejam aceitos sem lastro.
- **G5 (Otimização Empírica OpenVINO):** Testar o impacto do hint `LATENCY` no wrapper OpenVINO em benchmark controlado, mantendo a precisão e acurácia de ranking inalteradas.

### Não-Metas (Non-Goals)
- Não alterar a arquitetura monolítica modular (sem microserviços ou mensageria externa).
- Não introduzir cache semântico de respostas de LLM nesta etapa (risco clínico de falsas analogias).
- Não trocar o alocador de memória do sistema operacional sem evidência prévia de profiling de heap (sem adoção cega de jemalloc/mimalloc).
- Não alterar o modelo de linguagem (Gemma-4-E2B) nem o banco vetorial local (SQLite + arquivos npy).

### Anti-Metas (Anti-Goals)
- Jamais relaxar critérios clínicos de avaliação apenas para atingir 100% de métrica artificial.
- Nunca quebrar os contratos de API existentes (`/perguntar`, `/perguntar-stream`, `/deepsearch`, `/status`).
- Não introduzir dependências de compilação C/C++ pesadas que impeçam a execução em ambientes padronizados de desenvolvimento.

## 3. Abordagens Consideradas

1. **Abordagem A (Big Bang):** Reescrever o runtime para usar bibliotecas de terceiros integradas (LangChain/LlamaIndex), adotar cache semântico distribuído e substituir todo o ferramental de uma vez.
   - *Descartada:* Viola a soberania do código, introduz acoplamento excessivo e mascara a causa raiz de eventuais regressões.
2. **Abordagem B (Incremental — Escolhida):** Fortalecer as fronteiras existentes: restaurar o rigor da avaliação clínica, profissionalizar o ferramental com `uv`, `ruff` e testes de propriedades, e aplicar otimizações de runtime somente sob validação empírica rigorosa.

## 4. Decisões Arquiteturais
- **Rubrica de Avaliação:** Spans obrigatórios devem ser clinicamente suficientes. Alternativas de redação são aceitas somente se preservarem rigorosamente o mesmo fato (ex: "até 48 horas" vs "primeiras 48 horas"). Uma generalização ("grupos prioritários") não substitui uma especificação ("crianças na faixa etária de 6 meses a menores de 6 anos").
- **Ferramental:** Uso do `uv` como resolvedor oficial de ambiente e runner do Makefile. Configuração centralizada do `ruff` no `pyproject.toml`.
- **Reranker OpenVINO:** Configuração opcional do `ov::hint::PerformanceMode::LATENCY` e `cache_dir` gerenciada via `Settings`.
