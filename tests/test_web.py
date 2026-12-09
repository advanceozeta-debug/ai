"""웹 서버 테스트. 가짜 Claude 클라이언트로 API 키 없이 돌아갑니다."""

import json
from types import SimpleNamespace as NS

from fastapi.testclient import TestClient

from my_ai.web import create_app
from tests.test_my_ai import FakeClient


def test_chat_streams_text_and_tools(tmp_path):
    fake = FakeClient([
        NS(stop_reason="tool_use", content=[NS(type="tool_use", id="t1", name="remember", input={"fact": "고양이를 키움"})]),
        NS(stop_reason="end_turn", content=[NS(type="text", text="고양이 이름이 뭐예요?")]),
    ])
    web = TestClient(create_app(tmp_path, client=fake))

    assert web.get("/").status_code == 200
    assert [p["key"] for p in web.get("/api/personas").json()] == ["friend"]  # 기본은 오미크론 하나

    session_id = web.post("/api/session", json={"persona": "friend"}).json()["session_id"]
    res = web.post("/api/chat", json={"session_id": session_id, "message": "나 고양이 키워"})
    events = [json.loads(line) for line in res.text.splitlines()]
    assert events[0] == {"type": "tool", "name": "remember", "input": {"fact": "고양이를 키움"}}
    assert {"type": "text", "text": "고양이 이름이 뭐예요?"} in events
    assert events[-1] == {"type": "done"}
    assert web.get("/api/memory").json() == {"facts": ["고양이를 키움"]}


def test_chat_reports_errors(tmp_path):
    class Boom(FakeClient):
        def _stream(self, **kwargs):
            raise TypeError("Could not resolve authentication method")

    web = TestClient(create_app(tmp_path, client=Boom([])))
    session_id = web.post("/api/session", json={"persona": "friend"}).json()["session_id"]
    events = [json.loads(l) for l in web.post("/api/chat", json={"session_id": session_id, "message": "hi"}).text.splitlines()]
    assert events[0]["type"] == "error" and "API 키" in events[0]["message"]
    assert web.post("/api/chat", json={"session_id": "nope", "message": "hi"}).status_code == 404


def test_password_lock(tmp_path):
    web = TestClient(create_app(tmp_path, client=FakeClient([]), password="열려라참깨"))
    assert web.get("/api/auth").json() == {"required": True, "ok": False, "locked": False}
    assert web.get("/api/memory").status_code == 401
    assert web.get("/manifest.webmanifest").status_code == 200  # 홈 화면 설치용 파일은 로그인 없이
    assert web.post("/api/login", json={"password": "틀림"}).status_code == 401
    assert web.post("/api/login", json={"password": "열려라참깨"}).status_code == 200
    assert web.get("/api/auth").json()["ok"] is True
    assert web.get("/api/memory").status_code == 200


def test_locked_without_password(tmp_path):
    web = TestClient(create_app(tmp_path, client=FakeClient([]), locked=True))
    assert web.get("/api/auth").json()["locked"] is True
    assert web.post("/api/login", json={"password": ""}).status_code == 503
    assert web.post("/api/session", json={"persona": "friend"}).status_code == 401


def test_conversation_resumes_after_restart(tmp_path):
    fake = FakeClient([NS(stop_reason="end_turn", content=[NS(type="text", text="반가워요 지우님!")])])
    web = TestClient(create_app(tmp_path, client=fake))
    sid = web.post("/api/session", json={"persona": "friend"}).json()["session_id"]
    web.post("/api/chat", json={"session_id": sid, "message": "안녕, 나 지우야"})

    # 서버가 다시 켜진 상황: 새 앱, 같은 저장소
    fake2 = FakeClient([NS(stop_reason="end_turn", content=[NS(type="text", text="물론 기억하죠")])])
    web2 = TestClient(create_app(tmp_path, client=fake2))
    data = web2.post("/api/session", json={"persona": "friend"}).json()
    assert data["history"] == [{"role": "user", "text": "안녕, 나 지우야"}, {"role": "assistant", "text": "반가워요 지우님!"}]
    web2.post("/api/chat", json={"session_id": data["session_id"], "message": "내 이름 기억해?"})
    sent = fake2.calls[0]["messages"]
    assert [m["content"] for m in sent] == ["안녕, 나 지우야", "반가워요 지우님!", "내 이름 기억해?"]

    # 새 대화는 빈 기록으로 시작
    assert web2.post("/api/session", json={"persona": "friend", "resume": False}).json()["history"] == []


def test_omicron_creates_and_deletes_personas(tmp_path):
    prompt = "당신은 수학을 쉽게 설명해 주는 선생님 '피타'입니다. 차근차근 단계별로 설명해요."
    fake = FakeClient([
        NS(stop_reason="tool_use", content=[NS(type="tool_use", id="t1", name="create_persona",
           input={"name": "피타", "description": "수학을 쉽게 알려주는 선생님", "prompt": prompt})]),
        NS(stop_reason="end_turn", content=[NS(type="text", text="피타를 만들었어!")]),
        NS(stop_reason="end_turn", content=[NS(type="text", text="안녕, 나는 피타야")]),
    ])
    web = TestClient(create_app(tmp_path, client=fake))
    sid = web.post("/api/session", json={"persona": "friend"}).json()["session_id"]
    web.post("/api/chat", json={"session_id": sid, "message": "수학 도와줄 친구 만들어줘"})
    assert "create_persona" in {t["name"] for t in fake.calls[0]["tools"]}  # 오미크론만 만드는 도구를 가짐

    listed = web.get("/api/personas").json()
    assert [p["name"] for p in listed] == ["오미크론", "피타"]
    pita = listed[1]["key"]

    # 새 상대와 대화: 그 상대의 지시로 대화하고, 만드는 도구는 없음
    data = web.post("/api/session", json={"persona": pita}).json()
    assert data["name"] == "피타"
    web.post("/api/chat", json={"session_id": data["session_id"], "message": "안녕"})
    call = fake.calls[-1]
    assert call["system"].startswith(prompt)
    assert "create_persona" not in {t["name"] for t in call["tools"]}

    # 지우기
    from my_ai.storage import FileStore
    assert FileStore(tmp_path).delete_persona("피타") == "'피타'을(를) 지웠어요."
    assert web.post("/api/session", json={"persona": pita}).status_code == 404


def test_persona_validation(tmp_path):
    from my_ai.storage import FileStore
    from my_ai.tools import run_tool
    store = FileStore(tmp_path)
    result, is_error = run_tool("create_persona", {"name": "", "description": "x", "prompt": "y"}, store, tmp_path)
    assert is_error and "이름" in result
    ok = {"name": "코치", "description": "운동 코치", "prompt": "당신은 친절한 운동 코치입니다. 매일 짧은 운동을 추천해요."}
    assert run_tool("create_persona", ok, store, tmp_path)[0].startswith("'코치'을(를) 만들었어요")
    assert "이미 있어요" in run_tool("create_persona", ok, store, tmp_path)[0]


def test_postgres_store_retries_while_database_wakes(monkeypatch):
    import psycopg
    from my_ai import storage

    attempts = []

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, *a):
            return None

    def fake_connect(url, **kw):
        attempts.append(url)
        if len(attempts) < 3:
            raise psycopg.OperationalError("Couldn't connect to compute node")
        return Conn()

    monkeypatch.setattr(psycopg, "connect", fake_connect)
    monkeypatch.setattr(storage.time, "sleep", lambda s: None)
    storage.PostgresStore("postgresql://x")
    assert len(attempts) == 3  # 두 번 실패해도 세 번째에 연결
