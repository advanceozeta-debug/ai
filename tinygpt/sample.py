"""학습한 모델로 글 지어내기.

실행: python -m tinygpt.sample --run tinygpt_data/run1 --prompt "이 영화"
"""

import argparse
import json
from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .tokenizer import CharTokenizer


def load(run: Path) -> tuple[GPT, CharTokenizer]:
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    cfg = GPTConfig(**{k: cfg[k] for k in GPTConfig.__dataclass_fields__})
    model = GPT(cfg)
    model.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
    model.eval()
    return model, CharTokenizer.load(run / "vocab.json")


def complete(model: GPT, tok: CharTokenizer, prompt: str, length: int = 80, temperature: float = 0.8) -> str:
    start = prompt or "\n"  # 시작 글이 없으면 '새 줄의 처음'부터 지어내기
    idx = torch.tensor([tok.encode(start)], dtype=torch.long)
    out = model.generate(idx, length, temperature=temperature)[0].tolist()
    return tok.decode(out).lstrip("\n")


def main() -> None:
    p = argparse.ArgumentParser(description="작은 GPT로 글 이어쓰기")
    p.add_argument("--run", default="tinygpt_data/run1", help="train.py 가 저장한 폴더")
    p.add_argument("--prompt", default="", help="시작 글")
    p.add_argument("--length", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("-n", type=int, default=5, help="몇 개 만들지")
    a = p.parse_args()
    model, tok = load(Path(a.run))
    for _ in range(a.n):
        # 리뷰는 줄 단위라 첫 줄만 보여줍니다
        print("•", complete(model, tok, a.prompt, a.length, a.temperature).split("\n")[0])


if __name__ == "__main__":
    main()
