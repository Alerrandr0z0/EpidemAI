# Plano de implementação — Agente conversacional contextual (Fatia 2.1)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fazer o chat herdar corretamente o recorte analítico entre turnos, reconhecer follow-ups como “Qual foi o principal agente etiológico?” e produzir síntese natural em prosa.

**Architecture:** Manter o contrato determinístico atual (cartão + `FactPack` + guard) e corrigir três camadas: (1) segmentação/replay do turno analítico, (2) detecção de continuidade e herança de escopo, (3) dimensão etiológica e fallback em prosa. O caminho documental e o contrato epistêmico não são alterados.

**Tech Stack:** Python 3.12, FastAPI, Pydantic v2, SQLite, pytest.

**Spec:** `docs/archive/2026-11/FATIA2_CONTRATO.md` §§3.1, 11.1–11.2.

---

### Task 1: Segmentação de turno e preservação do contexto em turnos mistos

- [ ] Step 1: Escrever os testes que falham em `tests/test_estado_conversacional.py`
- [ ] Step 2: Rodar testes e verificar falha (RED)
- [ ] Step 3: Implementar `dividir_oracoes` em `analitico.py` e iterar orações em `extrair_contexto_ativo`
- [ ] Step 4: Rodar testes e verificar sucesso (GREEN)
- [ ] Step 5: Commit

### Task 2: Continuação analítica e herança de escopo

- [ ] Step 1: Escrever os testes que falham em `tests/test_estado_conversacional.py`
- [ ] Step 2: Rodar testes e verificar falha (RED)
- [ ] Step 3: Implementar `resolver_turno_com_historico` e detecção de continuação analítica
- [ ] Step 4: Rodar testes e verificar sucesso (GREEN)
- [ ] Step 5: Commit

### Task 3: Dimensão etiológica, rótulos e "principal"

- [ ] Step 1: Escrever os testes que falham em `tests/test_consulta_dados.py`, `tests/test_claims_guard.py` e `tests/test_semantica.py`
- [ ] Step 2: Rodar testes e verificar falha (RED)
- [ ] Step 3: Implementar `NOMES_CLASSI_FIN`, dimensão etiológica com `COALESCE` e reforço no ClaimsGuard
- [ ] Step 4: Rodar testes e verificar sucesso (GREEN)
- [ ] Step 5: Commit

### Task 4: Roteamento de follow-ups e domínios não suportados

- [ ] Step 1: Escrever os testes que falham em `tests/test_roteador.py`
- [ ] Step 2: Rodar testes e verificar falha (RED)
- [ ] Step 3: Atualizar padrões de dados e elipses no roteador
- [ ] Step 4: Rodar testes e verificar sucesso (GREEN)
- [ ] Step 5: Commit

### Task 5: Fallback determinístico em prosa e prompt ancorado

- [ ] Step 1: Escrever os testes que falham em `tests/test_fallback_analitico.py`
- [ ] Step 2: Rodar testes e verificar falha (RED)
- [ ] Step 3: Implementar fallback em prosa para séries e prompt ancorado sem enriquecimento municipal
- [ ] Step 4: Rodar testes e verificar sucesso (GREEN)
- [ ] Step 5: Commit

### Task 6: Integração do transcript e documentação

- [ ] Step 1: Escrever testes do transcript completo em `tests/test_api_analitico.py`
- [ ] Step 2: Rodar testes e verificar falha (RED)
- [ ] Step 3: Validar integração e documentar continuidade na `docs/archive/2026-11/FATIA2_CONTRATO.md`
- [ ] Step 4: Rodar suíte completa
- [ ] Step 5: Commit
