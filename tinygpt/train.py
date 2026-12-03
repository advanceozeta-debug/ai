"""작은 GPT 학습시키기.

실행 예 (노트북 CPU로 10~30분):
  python -m tinygpt.train --data tinygpt_data/text.txt --out tinygpt_data/run1

손실(loss)이 내려갈수록 다음 글자를 잘 맞힌다는 뜻이에요.
처음엔 약 8(아무렇게나 찍기)에서 시작해서, 2점대까지 내려가면 그럴듯한 문장이 나오기 시작해요.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .tokenizer import CharTokenizer


def get_batch(data: torch.Tensor, block_size: int, batch_size: int):
    """글 안에서 아무 위치나 골라 '입력 글자들'과 '한 칸 뒤 정답 글자들'을 잘라옵니다."""
    starts = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[s : s + block_size] for s in starts])
    y = torch.stack([data[s + 1 : s + block_size + 1] for s in starts])
    return x, y


@torch.no_grad()
def estimate_loss(model: GPT, data: torch.Tensor, block_size: int, batch_size: int, iters: int = 20) -> float:
    model.eval()
    losses = [model(*get_batch(data, block_size, batch_size))[1].item() for _ in range(iters)]
    model.train()
    return sum(losses) / len(losses)


def save(model: GPT, tok: CharTokenizer, out: Path, step: int, val_loss: float) -> None:
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    tok.save(out / "vocab.json")
    (out / "config.json").write_text(
        json.dumps({**model.cfg.__dict__, "step": step, "val_loss": round(val_loss, 4)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def train(args: argparse.Namespace) -> float:
    torch.manual_seed(args.seed)
    text = Path(args.data).read_text(encoding="utf-8")
    if args.max_chars:
        text = text[: args.max_chars]
    tok = CharTokenizer.from_text(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    split = int(len(data) * 0.9)  # 90%로 공부, 10%로 시험 (처음 보는 글로 실력 확인)
    train_data, val_data = data[:split], data[split:]

    cfg = GPTConfig(tok.vocab_size, args.block_size, args.n_layer, args.n_head, args.n_embd, args.dropout)
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    print(f"글자 {len(text):,}개, 아는 글자 {tok.vocab_size:,}종류, 모델 크기 {model.num_params() / 1e6:.2f}M 파라미터")

    best = float("inf")
    t0 = time.time()
    for step in range(1, args.steps + 1):
        # 학습률을 마지막으로 갈수록 천천히 줄여서 마무리를 안정적으로
        for g in opt.param_groups:
            g["lr"] = args.lr * (0.1 + 0.9 * (1 - step / args.steps))
        x, y = get_batch(train_data, cfg.block_size, args.batch_size)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()                                   # 각 숫자를 어느 방향으로 바꿔야 할지 계산
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()                                        # 조금씩 바꾸기 = 학습

        if step % args.eval_every == 0 or step == args.steps:
            val = estimate_loss(model, val_data, cfg.block_size, args.batch_size)
            print(f"step {step:>5}  학습 손실 {loss.item():.3f}  시험 손실 {val:.3f}  ({time.time() - t0:.0f}초)", flush=True)
            if val < best:
                best = val
                save(model, tok, Path(args.out), step, val)
    print(f"끝! 가장 좋은 모델(시험 손실 {best:.3f})을 {args.out} 에 저장했어요.")
    return best


def main() -> None:
    p = argparse.ArgumentParser(description="작은 GPT 학습")
    p.add_argument("--data", required=True, help="학습할 텍스트 파일")
    p.add_argument("--out", default="tinygpt_data/run1", help="모델 저장 폴더 (메모리카드도 가능)")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--block-size", type=int, default=64)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-embd", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--max-chars", type=int, default=0, help="글자 수 제한 (0이면 전부)")
    p.add_argument("--seed", type=int, default=1337)
    train(p.parse_args())


if __name__ == "__main__":
    main()
