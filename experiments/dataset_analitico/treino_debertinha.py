"""Utilitários para treinamento experimental do DeBERTinha."""

import hashlib
import json
from pathlib import Path

import torch
from torch import nn

DECISOES = ("executar", "clarificar", "fora_escopo", "nao_respondível")


def pesos_balanceados(rotulos: list[int]) -> list[float]:
    contagens = [rotulos.count(i) for i in range(len(DECISOES))]
    if not rotulos or any(n == 0 for n in contagens) or sum(contagens) != len(rotulos):
        raise ValueError("treino deve conter todas as classes válidas")
    return [len(rotulos) / (len(DECISOES) * n) for n in contagens]


def formatar_enunciado(row: dict) -> str:
    entrada = row["entrada"]
    pergunta = entrada["pergunta"]
    contexto = entrada.get("contexto") or []
    if contexto:
        return f"Histórico: {' | '.join(contexto)} | Pergunta: {pergunta}"
    return f"Pergunta: {pergunta}"


def carregar_particao(
    base: Path, parte: str, modo: str = "enunciado", *, sha256_esperado: str | None = None,
) -> list[tuple[str, str, int]]:
    if parte not in {"treino", "desenvolvimento"}:
        raise ValueError("somente treino e desenvolvimento são permitidos")
    if not sha256_esperado or len(sha256_esperado) != 64 or any(c not in "0123456789abcdef" for c in sha256_esperado):
        raise ValueError("SHA-256 confiável obrigatório para a partição")
    conteudo = (base / f"{parte}.jsonl").read_bytes()
    if hashlib.sha256(conteudo).hexdigest() != sha256_esperado:
        raise ValueError(f"SHA-256 divergente para {parte}")
    rows = []
    for linha in conteudo.decode("utf-8").splitlines():
        row = json.loads(linha)
        if modo == "enunciado":
            entrada = formatar_enunciado(row)
        elif modo == "integral":
            entrada = json.dumps(row["entrada"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        else:
            raise ValueError(f"modo de entrada desconhecido: {modo}")
        decisao = json.loads(row["alvo_json"])["decisao"]
        rows.append((row["id"], entrada, DECISOES.index(decisao)))
    return rows


def dividir_tokens(tokens: list[int], limite: int, especiais: int) -> list[list[int]]:
    """Divide sem perda, reservando espaço para os tokens especiais do modelo."""
    capacidade = limite - especiais
    if not tokens or especiais < 0 or capacidade <= 0:
        raise ValueError("entrada vazia ou limite de tokens inválido")
    return [tokens[i:i + capacidade] for i in range(0, len(tokens), capacidade)]


def tokenizar_blocos(texto, tokenizer, limite: int) -> dict[str, torch.Tensor]:
    tokens = tokenizer.encode(texto, add_special_tokens=False, truncation=False)
    blocos = dividir_tokens(tokens, limite, tokenizer.num_special_tokens_to_add(pair=False))
    if tokenizer.num_special_tokens_to_add(pair=False) != 2 or tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError("tokenizer deve usar CLS e SEP")
    ids = [[tokenizer.cls_token_id, *bloco, tokenizer.sep_token_id] for bloco in blocos]
    return tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt")


class ClassificadorBlocos(nn.Module):
    """Agrega representações CLS de blocos pertencentes a um único exemplo."""

    def __init__(self, encoder: nn.Module, dimensao: int, classes: int, dropout: float = 0.0):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classificador = nn.Linear(dimensao, classes)

    def forward(self, input_ids, attention_mask):
        blocos = self.encoder(input_ids=input_ids, attention_mask=attention_mask)[0]
        representacao = blocos[:, 0, :].mean(dim=0, keepdim=True)
        return self.classificador(self.dropout(representacao))


def treinar_epoca(model, exemplos, otimizador, dispositivo, pesos=None, acumulacao: int = 1) -> float:
    if acumulacao < 1:
        raise ValueError("acumulação deve ser >= 1")
    model.train()
    perdas = []
    otimizador.zero_grad(set_to_none=True)
    passos = 0
    for entrada, rotulo in exemplos:
        logits = model(**{k: v.to(dispositivo) for k, v in entrada.items()})
        alvo = torch.tensor([rotulo], dtype=torch.long, device=dispositivo)
        perda = nn.functional.cross_entropy(logits, alvo)
        if pesos is not None:
            perda = perda * pesos[rotulo]
        perda_acumulada = perda / acumulacao
        perda_acumulada.backward()
        passos += 1
        if passos % acumulacao == 0:
            otimizador.step()
            otimizador.zero_grad(set_to_none=True)
        perdas.append(perda.item())
    if passos % acumulacao != 0:
        fator = acumulacao / (passos % acumulacao)
        for grupo in otimizador.param_groups:
            for parametro in grupo["params"]:
                if parametro.grad is not None:
                    parametro.grad.mul_(fator)
        otimizador.step()
        otimizador.zero_grad(set_to_none=True)
    if not perdas:
        raise ValueError("treino vazio")
    return sum(perdas) / len(perdas)


@torch.no_grad()
def avaliar_decisoes(model, exemplos, dispositivo) -> dict:
    model.eval()
    matriz = [[0] * 4 for _ in range(4)]
    perdas = []
    for entrada, rotulo in exemplos:
        logits = model(**{k: v.to(dispositivo) for k, v in entrada.items()})
        alvo = torch.tensor([rotulo], dtype=torch.long, device=dispositivo)
        perdas.append(nn.functional.cross_entropy(logits, alvo).item())
        matriz[rotulo][int(logits.argmax(dim=-1).item())] += 1
    if not perdas:
        raise ValueError("avaliação vazia")
    return {"total": len(perdas), "loss": sum(perdas) / len(perdas),
            "acertos": sum(matriz[i][i] for i in range(4)), "matriz": matriz}


def ajustar_modelo(
    model, treino, desenvolvimento, otimizador, dispositivo, saida: Path, epocas: int,
    pesos=None, acumulacao: int = 1,
) -> dict:
    if epocas < 1:
        raise ValueError("é necessário ao menos uma época")
    saida.mkdir(parents=True, exist_ok=True)
    historico = []
    melhor_loss = float("inf")
    for epoca in range(1, epocas + 1):
        perda = treinar_epoca(model, treino, otimizador, dispositivo, pesos=pesos, acumulacao=acumulacao)
        resultado_treino = avaliar_decisoes(model, treino, dispositivo)
        resultado_dev = avaliar_decisoes(model, desenvolvimento, dispositivo)
        historico.append({
            "epoca": epoca,
            "loss_treino": perda,
            "treino": resultado_treino,
            "desenvolvimento": resultado_dev,
        })
        checkpoint = {
            "epoca": epoca, "modelo": model.state_dict(), "optimizer": otimizador.state_dict(),
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "treino": resultado_treino,
            "desenvolvimento": resultado_dev, "pesos": pesos,
        }
        torch.save(checkpoint, saida / "ultimo.pt")
        if resultado_dev["loss"] < melhor_loss:
            melhor_loss = resultado_dev["loss"]
            torch.save(checkpoint, saida / "melhor.pt")
    return {"epocas": historico}


def criar_otimizador(
    model: nn.Module, taxa: float, lr_encoder: float | None, lr_cabeca: float | None,
) -> torch.optim.AdamW:
    if (lr_encoder is None) != (lr_cabeca is None):
        raise ValueError("informe ambas as taxas discriminativas ou nenhuma")
    if lr_encoder is not None and not (hasattr(model, "encoder") and hasattr(model, "classificador")):
        raise ValueError("taxas discriminativas exigem encoder e classificador")
    if lr_encoder is not None and lr_cabeca is not None and hasattr(model, "encoder") and hasattr(model, "classificador"):
        return torch.optim.AdamW([
            {"params": model.encoder.parameters(), "lr": lr_encoder},
            {"params": model.classificador.parameters(), "lr": lr_cabeca},
        ])
    return torch.optim.AdamW(model.parameters(), lr=taxa)


def executar_treinamento(
    base: Path, saida: Path, tokenizer, model, dispositivo, epocas: int = 5,
    limite: int = 512, taxa: float = 0.0001, balancear: bool = False,
    modo: str = "enunciado", acumulacao: int = 1,
    lr_encoder: float | None = None, lr_cabeca: float | None = None,
    sha256_treino: str | None = None, sha256_desenvolvimento: str | None = None,
) -> dict:
    conjuntos = []
    for parte in ("treino", "desenvolvimento"):
        esperado = sha256_treino if parte == "treino" else sha256_desenvolvimento
        linhas = carregar_particao(base, parte, modo=modo, sha256_esperado=esperado)
        conjuntos.append([(tokenizar_blocos(texto, tokenizer, limite), rotulo) for _, texto, rotulo in linhas])
    model.to(dispositivo)
    otimizador = criar_otimizador(model, taxa=taxa, lr_encoder=lr_encoder, lr_cabeca=lr_cabeca)
    pesos = pesos_balanceados([rotulo for _, rotulo in conjuntos[0]]) if balancear else None
    relatorio = ajustar_modelo(
        model, *conjuntos, otimizador, dispositivo, saida, epocas,
        pesos=pesos, acumulacao=acumulacao,
    )
    relatorio.update({
        "classes": DECISOES, "taxa": taxa, "limite": limite, "pesos": pesos,
        "modo": modo, "acumulacao": acumulacao,
        "lr_encoder": lr_encoder, "lr_cabeca": lr_cabeca,
        "sha256_treino": sha256_treino, "sha256_desenvolvimento": sha256_desenvolvimento,
    })
    (saida / "metricas.json").write_text(json.dumps(relatorio, ensure_ascii=False, indent=2), encoding="utf-8")
    return relatorio
