"""터미널에서 AI와 대화하는 프로그램."""

import argparse
from pathlib import Path

from .agent import Agent, friendly_error
from .personas import DEFAULT_PERSONA, all_personas, resolve_persona
from .storage import FileStore

HELP = """명령어:
  /persona <이름>  대화 상대 바꾸기 (오미크론이 만든 상대 포함)
  /memory          기억하는 내용 보기
  /reset           대화 새로 시작
  /help            도움말
  /quit            종료"""


def main() -> None:
    parser = argparse.ArgumentParser(description="오미크론 — 나만의 AI 비서")
    parser.add_argument("--persona", default=DEFAULT_PERSONA, help="대화 상대 키 (기본: 오미크론)")
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--no-web", action="store_true", help="웹 검색 끄기")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    store = FileStore(args.data_dir)

    def new_agent(persona: str) -> Agent:
        return Agent(persona, args.data_dir, effort=args.effort, web_search=not args.no_web, store=store)

    persona = args.persona if resolve_persona(args.persona, store) else DEFAULT_PERSONA
    agent = new_agent(persona)
    info = resolve_persona(persona, store)
    print(f"🤖 {info['name']} ({info['description']})")
    print("대화 상대: " + ", ".join(p["name"] for p in all_personas(store)) + "   |   /help 로 명령어 보기\n")

    while True:
        try:
            user = input("나 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/quit", "/exit"):
            break
        if user == "/help":
            print(HELP)
            continue
        if user == "/memory":
            print(agent.memory.as_text())
            continue
        if user == "/reset":
            agent = new_agent(persona)
            print("(대화를 새로 시작합니다)")
            continue
        if user.startswith("/persona"):
            choice = user.removeprefix("/persona").strip()
            found = next((p for p in all_personas(store) if choice in (p["key"], p["name"])), None)
            if found is None:
                print("대화 상대: " + ", ".join(f"{p['name']}({p['description']})" for p in all_personas(store)))
                continue
            persona = found["key"]
            agent = new_agent(persona)
            print(f"🤖 {found['name']}(으)로 바뀌었어요.")
            continue

        print(f"{agent.name} > ", end="", flush=True)
        try:
            agent.ask(user, on_tool=lambda name, a: print(f"\n  [도구 사용: {name} {a}]", flush=True))
        except Exception as e:
            message = friendly_error(e)
            if message is None:
                raise
            print(f"\n{message}")
        print("\n")


if __name__ == "__main__":
    main()
