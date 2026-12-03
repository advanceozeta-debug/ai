"""작은 GPT: ChatGPT·Claude 와 같은 원리(트랜스포머)를 아주 작게 직접 만든 모델.

하는 일은 딱 하나예요: "지금까지 글자들을 보고, 다음 글자를 맞히기".
이걸 수없이 반복해서 연습(학습)하면, 글자를 하나씩 이어 붙여 문장을 지어낼 수 있게 됩니다.

구조 (아래에서 위로)
  글자 번호 → [글자 임베딩 + 위치 임베딩]   각 글자를 숫자 벡터로, 몇 번째 글자인지도 더함
           → [블록] × n_layer             블록 = 어텐션(앞 글자들 참고하기) + MLP(생각 정리)
           → [출력층]                      다음 글자가 무엇일지 점수 매기기
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int        # 아는 글자 수
    block_size: int = 64   # 한 번에 볼 수 있는 앞 글자 수 (기억 길이)
    n_layer: int = 4       # 블록을 몇 층 쌓을지
    n_head: int = 4        # 어텐션 '머리' 수 (서로 다른 관점으로 앞 글자를 봄)
    n_embd: int = 128      # 글자 하나를 나타내는 벡터 크기
    dropout: float = 0.1   # 학습 중 일부를 일부러 꺼서 외우기만 하는 걸 막음


class CausalSelfAttention(nn.Module):
    """어텐션: 각 글자가 '앞에 있는' 글자들 중 어떤 걸 참고할지 스스로 정합니다.
    (뒤 글자는 못 보게 가려요. 미래를 보고 맞히면 반칙이니까요.)"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)  # 질문(q)·열쇠(k)·내용(v) 만들기
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size)).view(1, 1, cfg.block_size, cfg.block_size)
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # 머리 여러 개로 나누기: (B, 머리, T, 머리당 크기)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        # 각 글자의 질문이 앞 글자들의 열쇠와 얼마나 맞는지 점수 계산
        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))  # 미래 가리기
        att = self.drop(F.softmax(att, dim=-1))  # 점수를 비율(합 1)로
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)  # 비율만큼 내용 섞기
        return self.drop(self.proj(y))


class Block(nn.Module):
    """트랜스포머 블록 하나 = 어텐션 + MLP. 각각 앞에 정규화, 뒤에 '원래 값 더하기'(잔차)."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)  # 글자 → 벡터
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)  # 위치 → 벡터
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)  # 벡터 → 다음 글자 점수
        self.head.weight = self.tok_emb.weight  # 입력·출력이 같은 글자표를 공유 (파라미터 절약)
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"한 번에 최대 {self.cfg.block_size}글자까지 볼 수 있어요"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))  # (B, T, 글자 수): 위치마다 '다음 글자' 점수
        loss = None
        if targets is not None:
            # 손실(loss): 정답 글자에 낮은 점수를 줄수록 커짐. 학습은 이걸 줄이는 과정.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new: int, temperature: float = 0.8, top_k: int | None = 50) -> torch.Tensor:
        """글자를 하나씩 뽑아 이어 붙입니다. temperature 가 높을수록 엉뚱하고 다양해져요."""
        for _ in range(max_new):
            ctx = idx[:, -self.cfg.block_size:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")  # 상위 k개 후보만 남기기
            nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
