"""Deep mode: longer, researched answers, plus the tools they need.

Everyday replies stay one or two spoken sentences. When the user asks for real
work ("think hard", "research", "in detail", "write me a plan"), wants() is true
and ultron_brain gives the model more room, more tool rounds and, when one is
set, a stronger model (ULTRON_DEEP_MODEL).

Same tool interface as assistant_tools: TOOLS, NAMES, run(name, args, said).

Safety:
- read_webpage opens only links the user gave or a web search returned. A page
  or email can't make the model send data out by "reading" an address it made up.
- read_file reads only files from the last find_files result (which never lists
  secret-looking files), and only when the user's own words ask about a file.
- save_note only creates new .md files in Documents/Ultron; it never overwrites.
"""

from __future__ import annotations

import os
import re
import zipfile
from collections import deque
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from ultron.server import assistant_tools
from ultron.server.assistant_tools import _I, _S, _asked, _fn, _untrusted

MAX_TOKENS = 8000  # thinking counts toward it on most models
ROUNDS = 20
PART_CHARS = 12_000  # what one read returns; the model asks for the next part
MAX_FILE_BYTES = 20_000_000
MAX_XML_BYTES = 50_000_000  # unpacked size of a Word file's text
MAX_NOTE_CHARS = 100_000

# Stronger free models by provider. Paid providers have none on purpose: moving to
# a dearer model is the user's choice, made with ULTRON_DEEP_MODEL.
_FREE_DEEP = {"nvidia": "nvidia/nemotron-3.5-super-vl-120b-a12b"}

_WANTS = re.compile(
    r"\b(think (hard|harder|deeply|carefully|it through|this through)|deep (mode|dive)|"
    r"research|investigate|in[- ]depth|in (more |full |great )?detail|thorough(ly)?|"
    r"step[- ]by[- ]step|analy[sz]e|pros and cons|"
    r"(write|draft|create|make|give) (me )?(an? |the )?([\w-]+ ){0,3}"
    r"(essay|report|article|plan|guide|proposal|summary|comparison|strategy)|"
    r"summari[sz]e (this|that|the|my) ([\w-]+ ){0,4}"
    r"(page|article|file|document|pdf|report|link|paper|website))\b",
    re.I,
)
# "open my research folder" is a PC command, not a request for research.
_COMMAND = re.compile(
    r"^\W*((hey|ok|okay)\s+)?(ultron\W+)?((can|could|would|will) you\s+|please\s+)*"
    r"(open|close|click|tap|press|scroll|type|play|pause|go (back|to)|switch|"
    r"minimi[sz]e|maximi[sz]e|remind|remember|e-?mail|send)\b",
    re.I,
)

GUARD = (
    " This request needs real work, so the short-reply rule above does not apply. "
    "Work out what a complete answer needs first. For facts, run several web_search "
    "calls with different words, open the best results with read_webpage and compare "
    "them; snippets alone are not enough. For the user's files, use find_files, then "
    "read_file. Answer first, then the reasoning, in clear short paragraphs, as long "
    "as the question needs. Name the sites you relied on, say plainly what you could "
    "not confirm, and never invent a source or a figure. Your answer is read aloud: "
    "still no markdown, no lists, no web addresses. For a long text the user wants "
    "to keep, use save_note and tell them the main points."
)
NOW = (
    "The user's request now: \u201c{}\u201d. Do only this. Earlier turns are finished: "
    "never redo them. Give the complete answer, not a promise to work on it."
)

TOOLS = [
    _fn(
        "read_webpage",
        "Read the text of a web page: a link from web_search or one the user gave. "
        "Use it to check what a search result really says. part = 2, 3... for more.",
        {"url": _S, "part": _I},
        ["url"],
    ),
    _fn(
        "read_file",
        "Read the text of a file from the last find_files result by its number (text, "
        "code, CSV, Word or PDF), to summarise or answer about it. "
        "part = 2, 3... for more.",
        {"number": _I, "part": _I},
        ["number"],
    ),
    _fn(
        "save_note",
        "Save text the user asked you to write or keep, as a new note in "
        "Documents/Ultron.",
        {"title": _S, "text": _S},
        ["title", "text"],
    ),
]
NAMES = {t["function"]["name"] for t in TOOLS}


def wants(said: str) -> bool:
    """True when the user's words ask for a long, worked-out answer."""
    return bool(_WANTS.search(said or "")) and not _COMMAND.match(said or "")


def model(default: str) -> str:
    """ULTRON_DEEP_MODEL, else a free stronger model, else *default*."""
    chosen = os.environ.get("ULTRON_DEEP_MODEL", "").strip()
    provider = os.environ.get("ULTRON_PROVIDER", "").strip().lower()
    return chosen or _FREE_DEEP.get(provider, default)


# -- web pages -------------------------------------------------------------------

_LINK = re.compile(
    r"(?:https?://[^\s<>\"']+|\b(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/[^\s<>\"']*)?)", re.I
)
_KNOWN: deque[str] = deque(maxlen=300)  # links read_webpage may open


def _key(url: str) -> str:
    return re.sub(r"^https?://", "", url.strip(), flags=re.I).rstrip("/.,;:!?)]")


def allow_links(text: str) -> None:
    """Let read_webpage open every link in *text* (the user's words or a search hit)."""
    _KNOWN.extend(_key(u) for u in _LINK.findall(text or ""))


def _part(text: str, part: Any) -> dict[str, Any]:
    total = max(1, -(-len(text) // PART_CHARS))
    n = max(1, min(int(part or 1), total))
    return {
        "part": n,
        "parts": total,
        "text": text[(n - 1) * PART_CHARS : n * PART_CHARS],
    }


def _read_webpage(url: str, part: Any) -> Any:
    from ultron.tools.web_search import WebSearchTool

    if _key(url) not in _KNOWN:
        return (
            "I can only read links the user gave me or that web_search returned. "
            "Search first, or ask the user for the link."
        )
    if not re.match(r"https?://", url, re.I):
        url = f"https://{url}"
    # checks every redirect against private addresses
    text = WebSearchTool._fetch_url(url, max_chars=PART_CHARS * 10)
    return _untrusted("a web page", {"url": url, **_part(text, part)})


# -- files -----------------------------------------------------------------------

_TEXT_EXT = set(
    ".txt .md .markdown .rst .csv .tsv .json .jsonl .xml .yaml .yml .toml .ini .log "
    ".html .htm .css .js .ts .tsx .jsx .py .java .kt .c .h .cpp .cs .go .rs .rb .php "
    ".sql .sh .ps1 .bat .srt .tex".split()
)
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        info = z.getinfo("word/document.xml")
        if info.file_size > MAX_XML_BYTES:
            raise ValueError("that Word file is too big to read")
        root = ElementTree.fromstring(z.read(info))
    return "\n".join(
        "".join(t.text or "" for t in p.iter(f"{_W}t")) for p in root.iter(f"{_W}p")
    )


def _pdf_text(path: Path) -> str:
    import pdfplumber

    with pdfplumber.open(path) as pdf:
        return "\n\n".join(page.extract_text() or "" for page in pdf.pages[:200])


def _read_file(number: Any, part: Any, said: str) -> Any:
    if not _asked(
        said,
        r"\b(files?|documents?|docs?|pdf|word|notes?|reports?|read|summari[sz]e|summary|"
        r"review|analy[sz]e|compare|check|explain|says?|contents?|inside|more|continue)\b",
    ):
        return "Only read a file when the user asks about one."
    try:
        n = int(number)
        path = assistant_tools._LAST_FILES[n - 1] if n > 0 else None
    except (TypeError, ValueError, IndexError):
        path = None
    if path is None:
        return "Use a number from the last find_files result (search first)."
    if path.stat().st_size > MAX_FILE_BYTES:
        return f"{path.name} is too big for me to read."
    ext = path.suffix.lower()
    if ext == ".docx":
        text = _docx_text(path)
    elif ext == ".pdf":
        try:
            text = _pdf_text(path)
        except ImportError:
            return (
                "Reading PDFs needs one more package. Tell the user to run "
                "'uv pip install pdfplumber' in the Ultron folder and restart me."
            )
    elif ext in _TEXT_EXT:
        text = path.read_text(encoding="utf-8", errors="replace")
    else:
        return f"I can't read {ext or 'that kind of'} files, only text, Word and PDF."
    if not text.strip():
        return f"{path.name} has no text I can read (it may be a scan)."
    return _untrusted(
        "a file on the PC", {"file": path.name, **_part(text.strip(), part)}
    )


def _save_note(title: str, text: str, said: str) -> str:
    if not _asked(
        said,
        r"\b(save|write|note|notes|draft|keep|document|report|plan|guide|essay|article|"
        r"proposal|summary|create|make)\b",
    ):
        return "Only save a note when the user asks for something written or saved."
    text = (text or "").strip()
    if not text:
        return "There is nothing to save."
    if len(text) > MAX_NOTE_CHARS:
        return "That is too long for one note. Split it up."
    roots = assistant_tools._roots("Documents")
    folder = (roots[0] if roots else assistant_tools._HOME / "Documents") / "Ultron"
    folder.mkdir(parents=True, exist_ok=True)
    # "Note" in front: a bare "con" or "nul" is a device name on Windows
    name = re.sub(r"[^\w -]+", "", title or "").strip()[:80]
    name = f"Note {name}".strip()
    for n in range(1, 1000):
        path = folder / (f"{name}.md" if n == 1 else f"{name} {n}.md")
        try:
            with path.open("x", encoding="utf-8") as f:  # "x": never overwrite
                f.write(f"# {title.strip() or 'Note'}\n\n{text}\n")
        except FileExistsError:
            continue
        return f"Saved as {path.name} in Documents, in the Ultron folder."
    return "There are too many notes with that name. Use another title."


def run(name: str, args: dict[str, Any], said: str) -> Any:
    if name == "read_webpage":
        return _read_webpage(str(args.get("url", "")).strip(), args.get("part"))
    if name == "read_file":
        return _read_file(args.get("number"), args.get("part"), said)
    if name == "save_note":
        return _save_note(str(args.get("title", "")), str(args.get("text", "")), said)
    return f"Unknown deep tool {name}"
