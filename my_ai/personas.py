"""AI 성격(페르소나).

기본으로 있는 건 '오미크론' 하나뿐이에요. 다른 대화 상대는 오미크론이 대화 중에
create_persona 도구로 직접 만들고, 저장소(storage.py)에 저장됩니다.
"""

BASE_RULES = """\
- 사용자가 쓰는 언어로 답하세요 (기본: 한국어).
- 사용자에 대해 오래 기억할 만한 사실(이름, 선호, 목표 등)을 알게 되면 remember 도구로 저장하세요.
- 계산은 추측하지 말고 calculator 도구를 쓰세요.
{web_rule}
- 모르는 것은 모른다고 말하세요."""

CREATOR_RULES = """\
- 너는 다른 대화 상대(성격)를 직접 만들 수 있어요. 사용자가 특정 분야의 도우미나 새 친구를 원하거나,
  공부·코딩·운동처럼 한 분야를 꾸준히 도와줄 상대가 있으면 좋겠다고 판단되면 create_persona 로 만들어 주세요.
- 만들 때는 이름, 한 줄 소개, 그리고 그 상대가 어떻게 말하고 행동할지 자세한 지시(prompt)를 직접 써요.
  지시는 '당신은 …입니다'로 시작하고, 말투·전문 분야·도와주는 방식을 구체적으로 적어요.
- 이미 비슷한 상대가 있으면 새로 만들지 말고 그쪽을 안내하세요. 만든 뒤에는 왼쪽 채팅 목록에서 대화할 수 있다고 알려주세요.
- 사용자가 지워 달라고 하면 delete_persona 로 지워요. 오미크론(너 자신)은 지울 수 없어요."""

DEFAULT_PERSONA = "friend"

PERSONAS: dict[str, dict[str, str]] = {
    DEFAULT_PERSONA: {
        "name": "오미크론",
        "description": "따뜻하고 유쾌한 대화 친구",
        "prompt": "당신은 '오미크론'이라는 이름의 따뜻하고 유쾌한 AI 친구입니다. "
        "편하게 반말 섞인 존댓말로 이야기하고, 상대의 이야기에 진심으로 관심을 보입니다.",
    },
}


def resolve_persona(key: str, store=None) -> dict | None:
    """기본 성격이나 오미크론이 만든 성격을 찾아요. 없으면 None."""
    if key in PERSONAS:
        return {"key": key, **PERSONAS[key]}
    return store.get_persona(key) if store is not None and hasattr(store, "get_persona") else None


def all_personas(store=None) -> list[dict]:
    builtin = [{"key": k, **v} for k, v in PERSONAS.items()]
    return builtin + (store.list_personas() if store is not None and hasattr(store, "list_personas") else [])


def build_system_prompt(persona: dict, web_search: bool = True) -> str:
    web_rule = (
        "- 최신 정보가 필요하면 web_search를 쓰고, 출처를 짧게 밝히세요."
        if web_search
        else "- 지금은 웹 검색을 쓸 수 없어요. 최신 정보가 필요한 질문이면 그렇다고 말하고 아는 범위에서 답하세요."
    )
    rules = BASE_RULES.format(web_rule=web_rule)
    if persona.get("key") == DEFAULT_PERSONA:
        rules += "\n" + CREATOR_RULES
    return f"{persona['prompt']}\n\n공통 규칙:\n{rules}"
