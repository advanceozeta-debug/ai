"""오미크론의 저장소: 장기 기억과 대화 기록.

DATABASE_URL 이 있으면 PostgreSQL(예: Neon)에, 없으면 data/ 폴더의 JSON 파일에 저장합니다.
대화 기록은 사람이 읽는 글(질문과 답)만 저장하고, 다시 열 때 그 글로 대화를 이어갑니다.
"""

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .memory import Memory


MAX_PERSONAS = 12


def _check_persona(name: str, description: str, prompt: str) -> tuple[str, str, str]:
    name, description, prompt = name.strip(), description.strip(), prompt.strip()
    if not (1 <= len(name) <= 20):
        raise ValueError("이름은 1~20자로 해 주세요")
    if not (1 <= len(description) <= 60):
        raise ValueError("한 줄 소개는 1~60자로 해 주세요")
    if not (20 <= len(prompt) <= 2000):
        raise ValueError("지시(prompt)는 20~2000자로 자세히 써 주세요")
    return name, description, prompt


class FileStore(Memory):
    """data/memory.json + data/conversations/<id>.json"""

    def __init__(self, data_dir: Path):
        super().__init__(data_dir / "memory.json")
        self.conv_dir = data_dir / "conversations"
        self.persona_path = data_dir / "personas.json"

    # 오미크론이 만든 대화 상대
    def list_personas(self) -> list[dict]:
        return json.loads(self.persona_path.read_text(encoding="utf-8")) if self.persona_path.exists() else []

    def get_persona(self, key: str) -> dict | None:
        return next((p for p in self.list_personas() if p["key"] == key), None)

    def add_persona(self, name: str, description: str, prompt: str) -> str:
        name, description, prompt = _check_persona(name, description, prompt)
        personas = self.list_personas()
        if any(p["name"] == name for p in personas):
            return f"'{name}'은(는) 이미 있어요."
        if len(personas) >= MAX_PERSONAS:
            return f"대화 상대는 {MAX_PERSONAS}명까지 만들 수 있어요. 먼저 하나를 지워 주세요."
        personas.append({"key": "p_" + uuid.uuid4().hex[:10], "name": name, "description": description, "prompt": prompt})
        self.persona_path.parent.mkdir(parents=True, exist_ok=True)
        self.persona_path.write_text(json.dumps(personas, ensure_ascii=False, indent=2), encoding="utf-8")
        return f"'{name}'을(를) 만들었어요. 채팅 목록에서 대화할 수 있어요."

    def delete_persona(self, name: str) -> str:
        personas = self.list_personas()
        keep = [p for p in personas if p["name"] != name.strip()]
        if len(keep) == len(personas):
            return f"'{name}'이라는 대화 상대가 없어요."
        self.persona_path.write_text(json.dumps(keep, ensure_ascii=False, indent=2), encoding="utf-8")
        return f"'{name}'을(를) 지웠어요."

    def new_conversation(self, persona: str) -> str:
        conv_id = uuid.uuid4().hex
        self._write(conv_id, {"persona": persona, "created": _now(), "messages": []})
        return conv_id

    def latest_conversation(self, persona: str) -> str | None:
        if not self.conv_dir.exists():
            return None
        convs = [(json.loads(p.read_text(encoding="utf-8")), p.stem) for p in self.conv_dir.glob("*.json")]
        convs = [(c["created"], cid) for c, cid in convs if c["persona"] == persona]
        return max(convs)[1] if convs else None

    def load_messages(self, conv_id: str) -> list[dict]:
        path = self.conv_dir / f"{conv_id}.json"
        return json.loads(path.read_text(encoding="utf-8"))["messages"] if path.exists() else []

    def append_messages(self, conv_id: str, messages: list[dict]) -> None:
        path = self.conv_dir / f"{conv_id}.json"
        conv = json.loads(path.read_text(encoding="utf-8"))
        conv["messages"].extend(messages)
        self._write(conv_id, conv)

    def _write(self, conv_id: str, conv: dict) -> None:
        self.conv_dir.mkdir(parents=True, exist_ok=True)
        (self.conv_dir / f"{conv_id}.json").write_text(json.dumps(conv, ensure_ascii=False), encoding="utf-8")


SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id BIGSERIAL PRIMARY KEY,
    fact TEXT NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    persona TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS messages (
    id BIGSERIAL PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    text TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS messages_conversation_idx ON messages (conversation_id, id);
CREATE INDEX IF NOT EXISTS conversations_persona_idx ON conversations (persona, created_at DESC);
CREATE TABLE IF NOT EXISTS personas (
    key TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL,
    prompt TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""


class PostgresStore:
    """같은 기능을 PostgreSQL 에 저장합니다. 요청이 적으니 호출마다 연결합니다."""

    def __init__(self, url: str, retries: int = 6):
        import psycopg

        def connect():
            # Neon 무료 등급은 쉬다가 깨어나는 데 몇 초 걸려요. 첫 연결이 실패하면 잠깐 기다렸다 다시 시도합니다.
            for attempt in range(retries):
                try:
                    return psycopg.connect(url, autocommit=True, connect_timeout=10)
                except psycopg.OperationalError:
                    if attempt == retries - 1:
                        raise
                    time.sleep(min(2 ** attempt, 15))

        self._connect = connect
        with self._connect() as conn:
            conn.execute(SCHEMA)

    @property
    def facts(self) -> list[str]:
        with self._connect() as conn:
            return [r[0] for r in conn.execute("SELECT fact FROM memories ORDER BY id")]

    def add(self, fact: str) -> str:
        fact = fact.strip()
        if not fact:
            return "저장할 내용이 비어 있습니다."
        with self._connect() as conn:
            cur = conn.execute("INSERT INTO memories (fact) VALUES (%s) ON CONFLICT (fact) DO NOTHING", (fact,))
        return f"기억했습니다: {fact}" if cur.rowcount else "이미 기억하고 있는 내용입니다."

    def forget(self, keyword: str) -> str:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM memories WHERE strpos(fact, %s) > 0", (keyword,))
        return f"{cur.rowcount}개의 기억을 지웠습니다."

    def as_text(self) -> str:
        facts = self.facts
        return "\n".join(f"- {f}" for f in facts) if facts else "(아직 기억하는 내용 없음)"

    def list_personas(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, name, description, prompt FROM personas ORDER BY created_at")
            return [{"key": k, "name": n, "description": d, "prompt": p} for k, n, d, p in rows]

    def get_persona(self, key: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT key, name, description, prompt FROM personas WHERE key = %s", (key,)).fetchone()
        return {"key": row[0], "name": row[1], "description": row[2], "prompt": row[3]} if row else None

    def add_persona(self, name: str, description: str, prompt: str) -> str:
        name, description, prompt = _check_persona(name, description, prompt)
        with self._connect() as conn:
            (count,) = conn.execute("SELECT count(*) FROM personas").fetchone()
            if count >= MAX_PERSONAS:
                return f"대화 상대는 {MAX_PERSONAS}명까지 만들 수 있어요. 먼저 하나를 지워 주세요."
            cur = conn.execute(
                "INSERT INTO personas (key, name, description, prompt) VALUES (%s, %s, %s, %s) ON CONFLICT (name) DO NOTHING",
                ("p_" + uuid.uuid4().hex[:10], name, description, prompt),
            )
        return f"'{name}'을(를) 만들었어요. 채팅 목록에서 대화할 수 있어요." if cur.rowcount else f"'{name}'은(는) 이미 있어요."

    def delete_persona(self, name: str) -> str:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM personas WHERE name = %s", (name.strip(),))
        return f"'{name}'을(를) 지웠어요." if cur.rowcount else f"'{name}'이라는 대화 상대가 없어요."

    def new_conversation(self, persona: str) -> str:
        conv_id = uuid.uuid4().hex
        with self._connect() as conn:
            conn.execute("INSERT INTO conversations (id, persona) VALUES (%s, %s)", (conv_id, persona))
        return conv_id

    def latest_conversation(self, persona: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM conversations WHERE persona = %s ORDER BY created_at DESC LIMIT 1", (persona,)
            ).fetchone()
        return row[0] if row else None

    def load_messages(self, conv_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT role, text FROM messages WHERE conversation_id = %s ORDER BY id", (conv_id,))
            return [{"role": role, "text": text} for role, text in rows]

    def append_messages(self, conv_id: str, messages: list[dict]) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO messages (conversation_id, role, text) VALUES (%s, %s, %s)",
                    [(conv_id, m["role"], m["text"]) for m in messages],
                )


def open_store(data_dir: Path, database_url: str | None):
    return PostgresStore(database_url) if database_url else FileStore(data_dir)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
