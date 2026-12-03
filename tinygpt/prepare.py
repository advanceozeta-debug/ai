"""학습용 한국어 글 받기.

기본 데이터: 네이버 영화 리뷰 15만 개 (NSMC, 퍼블릭 도메인 CC0)
  https://github.com/e9t/nsmc
리뷰 글만 뽑아서 한 줄에 하나씩 text.txt 로 저장합니다.
내 글(일기, 소설 등)로 학습하고 싶으면 이 단계 대신 텍스트 파일을 직접 만들어 train.py --data 로 주면 돼요.

실행: python -m tinygpt.prepare --out D:/tinygpt_data   (메모리카드 경로 등)
"""

import argparse
import urllib.request
from pathlib import Path

NSMC_URL = "https://raw.githubusercontent.com/e9t/nsmc/master/ratings_train.txt"


def prepare_nsmc(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / "nsmc_raw.txt"
    if not raw.exists():
        print("영화 리뷰 데이터를 내려받는 중... (약 14MB)")
        urllib.request.urlretrieve(NSMC_URL, raw)
    lines = raw.read_text(encoding="utf-8").splitlines()[1:]  # 첫 줄은 제목
    reviews = [parts[1].strip() for line in lines if len(parts := line.split("\t")) == 3 and parts[1].strip()]
    text_path = out_dir / "text.txt"
    text_path.write_text("\n".join(reviews), encoding="utf-8")
    print(f"리뷰 {len(reviews):,}개, {sum(map(len, reviews)):,}글자 → {text_path}")
    return text_path


def main() -> None:
    parser = argparse.ArgumentParser(description="학습용 한국어 글 받기")
    parser.add_argument("--out", type=Path, default=Path("tinygpt_data"), help="저장할 폴더 (메모리카드도 가능)")
    prepare_nsmc(parser.parse_args().out)


if __name__ == "__main__":
    main()
