"""글자 단위 토크나이저: 글자 하나하나에 번호를 붙여서 숫자로 바꿉니다.

AI 는 글자를 직접 읽지 못하고 숫자만 다룰 수 있어요.
'안녕' → [512, 731] 처럼 바꾸는 게 encode, 그 반대가 decode 입니다.
"""

import json
from pathlib import Path

UNKNOWN = "�"  # 처음 보는 글자는 이 기호(�)로 바꿉니다


class CharTokenizer:
    def __init__(self, chars: list[str]):
        self.chars = chars
        self.index = {c: i for i, c in enumerate(chars)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls([UNKNOWN] + sorted(set(text) - {UNKNOWN}))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        return [self.index.get(c, 0) for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.chars, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        return cls(json.loads(path.read_text(encoding="utf-8")))
