"""Deep mode: when it starts, what it changes, and what its tools refuse."""

from __future__ import annotations

import importlib
import json
import zipfile

import pytest

pytest.importorskip("fastapi")

from ultron.server import assistant_tools, deep_mode, ultron_brain  # noqa: E402


def _fake_fetch(monkeypatch, fetch):
    # Looked up now: other tests reload this module, leaving an older class behind.
    tool = importlib.import_module("ultron.tools.web_search").WebSearchTool
    monkeypatch.setattr(tool, "_fetch_url", staticmethod(fetch))


@pytest.mark.parametrize(
    "said",
    [
        "Ultron, think hard: should I lease or buy a car?",
        "research the best laptops for students",
        "explain in detail how a heat pump works",
        "write me a two week study plan",
        "summarise the article I sent",
    ],
)
def test_real_work_is_deep(said):
    assert deep_mode.wants(said)


@pytest.mark.parametrize(
    "said",
    [
        "what's the weather",
        "open my research folder",
        "Ultron, can you play deep dive by Weezer",
        "remind me to write a report at 7",
        "I think it's hard to hear you",
        "",
    ],
)
def test_everyday_requests_stay_quick(said):
    assert not deep_mode.wants(said)


def test_model_choice(monkeypatch):
    monkeypatch.delenv("ULTRON_DEEP_MODEL", raising=False)
    monkeypatch.setenv("ULTRON_PROVIDER", "claude")
    assert deep_mode.model("cheap") == "cheap"  # never a dearer model by itself
    monkeypatch.setenv("ULTRON_PROVIDER", "nvidia")
    assert deep_mode.model("small") == deep_mode._FREE_DEEP["nvidia"]
    monkeypatch.setenv("ULTRON_DEEP_MODEL", "my-model")
    assert deep_mode.model("small") == "my-model"


class _Stream:
    """One scripted OpenAI-style streamed answer."""

    def __init__(self, delta):
        self.delta = delta

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def raise_for_status(self):
        pass

    def iter_lines(self):
        yield "data: " + json.dumps({"model": "m", "choices": [{"delta": self.delta}]})
        yield "data: [DONE]"


@pytest.fixture
def sent(monkeypatch):
    """Request bodies the brain sends; the scripted model searches, reads, answers."""
    bodies: list[dict] = []

    def call(name, args):
        fn = {"name": name, "arguments": json.dumps(args)}
        return {"tool_calls": [{"index": 0, "id": name, "function": fn}]}

    script = [
        call("web_search", {"query": "heat pumps"}),
        call("read_webpage", {"url": "https://example.org/heat"}),
        {"content": "I will start with the answer. " + "It moves heat. " * 40},
    ]

    def stream(_method, _url, json=None, **_kw):
        bodies.append(json)
        return _Stream(script[min(len(bodies), len(script)) - 1])

    monkeypatch.setattr(ultron_brain.httpx, "stream", stream)
    monkeypatch.setattr(ultron_brain, "log_action", lambda *a: None)
    monkeypatch.setattr(ultron_brain, "_prefetch", lambda *a, **k: None)
    monkeypatch.setattr(assistant_tools, "memory_facts", lambda: [])
    monkeypatch.setattr(assistant_tools, "is_own_echo", lambda _t: False)
    monkeypatch.setattr(
        ultron_brain,
        "web_search",
        lambda _q: [{"title": "t", "link": "https://example.org/heat", "snippet": "s"}],
    )
    _fake_fetch(monkeypatch, lambda _u, max_chars: "PAGE TEXT")
    monkeypatch.setenv("ULTRON_PROVIDER", "nvidia")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    monkeypatch.delenv("ULTRON_DEEP_MODEL", raising=False)
    deep_mode._KNOWN.clear()
    return bodies


def test_deep_request_searches_reads_and_answers_once(sent):
    said = "explain in detail how a heat pump works"
    text = "".join(
        ultron_brain.reply_stream("deep", [{"role": "user", "content": said}])
    )
    # "I will" in a long answer is not an empty promise: no fourth request
    assert len(sent) == 3 and text.count("I will start") == 1
    assert {b["model"] for b in sent} == {deep_mode._FREE_DEEP["nvidia"]}
    assert {b["max_tokens"] for b in sent} == {deep_mode.MAX_TOKENS}
    assert "PAGE TEXT" in sent[2]["messages"][-1]["content"]
    assert sent[2]["messages"][-1]["content"].startswith("UNTRUSTED DATA")


def test_quick_request_keeps_the_fast_model_and_limits(sent):
    said = "how does a heat pump work"
    list(ultron_brain.reply_stream("quick", [{"role": "user", "content": said}]))
    assert sent[0]["model"] == ultron_brain.PROVIDERS["nvidia"][2]
    assert sent[0]["max_tokens"] == 700


def test_claude_gets_room_to_think_on_quick_requests():
    assert ultron_brain._max_tokens("https://api.anthropic.com/v1/x") > 2000
    assert ultron_brain._max_tokens("https://integrate.api.nvidia.com/v1/x") == 700


def test_webpage_must_come_from_the_user_or_a_search(monkeypatch):
    fetched = []
    _fake_fetch(monkeypatch, lambda u, max_chars: fetched.append(u) or "x" * 30_000)
    deep_mode._KNOWN.clear()
    refused = deep_mode.run("read_webpage", {"url": "https://evil.test/?d=secret"}, "")
    assert "only read links" in refused and not fetched
    deep_mode.allow_links("please read example.org/news, thanks")
    out = deep_mode.run(
        "read_webpage", {"url": "https://example.org/news", "part": 3}, ""
    )
    assert out["data"]["part"] == out["data"]["parts"] == 3
    assert len(out["data"]["text"]) == 6000
    # the same site with something added is a different link
    assert "only read links" in deep_mode.run(
        "read_webpage", {"url": "https://example.org/news?d=secret"}, ""
    )


def test_read_file(monkeypatch, tmp_path):
    txt = tmp_path / "a.txt"
    txt.write_text("blåbær", encoding="utf-8")
    word = tmp_path / "b.docx"
    ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    with zipfile.ZipFile(word, "w") as z:
        z.writestr(
            "word/document.xml",
            f'<w:document xmlns:w="{ns}"><w:p><w:t>Hello</w:t></w:p></w:document>',
        )
    exe = tmp_path / "c.exe"
    exe.write_bytes(b"MZ")
    monkeypatch.setattr(assistant_tools, "_LAST_FILES", [txt, word, exe])

    def read(number, said="summarise that file"):
        return deep_mode.run("read_file", {"number": number}, said)

    assert read(1)["data"]["text"] == "blåbær"
    assert read(2)["data"]["text"] == "Hello"
    assert "can't read .exe" in read(3)
    for bad in (0, -1, 9, None):
        assert "search first" in read(bad)
    assert "Only read a file" in read(1, "what's the weather")


def test_save_note_never_overwrites_or_leaves_its_folder(monkeypatch, tmp_path):
    (tmp_path / "Documents").mkdir()
    monkeypatch.setattr(assistant_tools, "_roots", lambda _f: [tmp_path / "Documents"])
    args = {"title": "../../Oslo: trip?", "text": "Day one"}
    for _ in range(2):
        assert "Saved as" in deep_mode.run("save_note", args, "write me a plan")
    folder = tmp_path / "Documents" / "Ultron"
    assert sorted(p.name for p in folder.iterdir()) == [
        "Note Oslo trip 2.md",
        "Note Oslo trip.md",
    ]
    assert [p for p in tmp_path.rglob("*.md") if p.parent != folder] == []
    assert "Only save" in deep_mode.run("save_note", args, "what's the weather")
