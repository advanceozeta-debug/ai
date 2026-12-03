"""작은 GPT 테스트: 아주 짧은 글을 외우게 해서 손실이 내려가는지(=학습이 되는지) 확인."""

import argparse

import torch

from tinygpt.model import GPT, GPTConfig
from tinygpt.sample import complete, load
from tinygpt.tokenizer import CharTokenizer
from tinygpt.train import train


def test_tokenizer_roundtrip():
    tok = CharTokenizer.from_text("안녕 오미크론")
    assert tok.decode(tok.encode("오미크론 안녕")) == "오미크론 안녕"
    assert tok.encode("쀍") == [0]  # 처음 보는 글자


def test_model_cannot_see_future():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=10, block_size=8, n_layer=1, n_head=2, n_embd=16, dropout=0.0)).eval()
    a = torch.tensor([[1, 2, 3, 4]])
    b = torch.tensor([[1, 2, 3, 9]])  # 마지막 글자만 다름
    la, _ = model(a)
    lb, _ = model(b)
    assert torch.allclose(la[:, :3], lb[:, :3])  # 앞 위치들은 뒤 글자에 영향받지 않아야 함


def test_learns_and_samples(tmp_path):
    data = tmp_path / "text.txt"
    data.write_text("오미크론은 따뜻한 친구예요.\n" * 200, encoding="utf-8")
    args = argparse.Namespace(
        data=str(data), out=str(tmp_path / "run"), steps=150, batch_size=16, block_size=16,
        n_layer=2, n_head=2, n_embd=32, dropout=0.0, lr=3e-3, eval_every=50, max_chars=0, seed=0,
    )
    assert train(args) < 0.5  # 같은 문장을 반복해서 보면 거의 외워야 함
    model, tok = load(tmp_path / "run")
    assert complete(model, tok, "오미크론은", length=10, temperature=0.1).startswith("오미크론은 따뜻한")
