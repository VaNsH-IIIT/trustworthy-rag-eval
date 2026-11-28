"""Fetch, pin and load the Wikipedia corpus.

Reproducibility: `fetch_corpus` stores every article's plain text together with
the Wikipedia revision id it came from in `articles.jsonl`. That file is
committed, so every later stage (and every reviewer) works on exactly the same
text even after the live articles are edited. The revision id is kept so each
article can be traced back to https://en.wikipedia.org/w/index.php?oldid=<revid>.
"""

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

API_URL = "https://en.wikipedia.org/w/api.php"
# Wikimedia asks API clients to identify themselves.
USER_AGENT = "trustworthy-rag-assignment/0.1 (educational project; python-requests)"

# Reference-style sections carry no answerable facts, only noise for retrieval.
SKIP_SECTIONS = {
    "see also", "references", "external links", "further reading", "notes",
    "bibliography", "citations", "sources", "footnotes", "notes and references",
}

HEADING_RE = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$", re.MULTILINE)


@dataclass
class Section:
    heading: str  # full path, e.g. "History > Early instruments"
    text: str


@dataclass
class Document:
    doc_id: str
    title: str
    revid: int
    timestamp: str
    url: str
    sections: list[Section]


# --- Parsing -----------------------------------------------------------------

def slugify(title: str) -> str:
    """Stable, filesystem-safe id: 'Coordinate-measuring machine' -> 'coordinate_measuring_machine'."""
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")


def strip_math(text: str) -> str:
    """Remove '{\\displaystyle ...}' LaTeX residue that plain-text extracts leave behind.

    The braces can be nested, so a regex is not enough: walk the string and
    track depth until the matching closing brace.
    """
    marker = "{\\displaystyle"
    out, i = [], 0
    while (start := text.find(marker, i)) != -1:
        out.append(text[i:start])
        depth, j = 0, start
        while j < len(text):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
            if depth == 0:
                break
        i = j
    out.append(text[i:])
    return "".join(out)


def clean_text(text: str) -> str:
    text = strip_math(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def split_sections(extract: str) -> list[Section]:
    """Split a plain-text extract on '== Heading ==' markers.

    Headings are tracked as a path ("History > Early instruments") so a chunk
    always knows where it came from. Reference-style sections, and anything
    nested under them, are dropped. Empty sections are dropped.
    """
    sections: list[Section] = []
    path: list[str] = []          # heading stack, one entry per level
    heading, last_end = "Summary", 0  # text before the first heading is the lead

    def flush(body: str, heading_path: list[str]) -> None:
        body = clean_text(body)
        if body and not any(h.lower() in SKIP_SECTIONS for h in heading_path):
            sections.append(Section(" > ".join(heading_path) or "Summary", body))

    for m in HEADING_RE.finditer(extract):
        flush(extract[last_end:m.start()], path if path else [heading])
        level = len(m.group(1)) - 2   # "==" is level 0
        path = path[:level] + [m.group(2)]
        last_end = m.end()
    flush(extract[last_end:], path if path else [heading])
    return sections


# --- Fetching ----------------------------------------------------------------

def get_with_retry(session: requests.Session, params: dict, max_tries: int = 5) -> dict:
    """GET the API; on HTTP 429 (rate limited) wait as asked and try again."""
    for attempt in range(1, max_tries + 1):
        resp = session.get(API_URL, params=params, timeout=30)
        if resp.status_code != 429 or attempt == max_tries:
            resp.raise_for_status()
            return resp.json()
        wait_s = int(resp.headers.get("Retry-After", 5 * attempt))
        print(f"  rate limited, waiting {wait_s}s ...")
        time.sleep(wait_s)
    raise AssertionError("unreachable")


def fetch_article(title: str, session: requests.Session) -> Document:
    """Fetch the current plain text of one article plus its revision id."""
    params = {
        "action": "query", "format": "json", "formatversion": 2,
        "titles": title, "redirects": 1,
        "prop": "extracts|revisions|info",
        "explaintext": 1, "exsectionformat": "wiki",  # keeps '== H ==' markers
        "rvprop": "ids|timestamp", "inprop": "url",
    }
    page = get_with_retry(session, params)["query"]["pages"][0]
    if page.get("missing"):
        raise ValueError(f"Wikipedia article not found: {title!r}")
    rev = page["revisions"][0]
    return Document(
        doc_id=slugify(page["title"]),
        title=page["title"],
        revid=rev["revid"],
        timestamp=rev["timestamp"],
        url=page["fullurl"],
        sections=split_sections(page["extract"]),
    )


def read_titles(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]


def fetch_corpus(titles_path: Path, out_path: Path, delay_s: float = 1.0) -> list[Document]:
    """Download every title and write the pinned snapshot."""
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    docs = []
    for title in read_titles(titles_path):
        doc = fetch_article(title, session)
        print(f"  {doc.title:<50} rev {doc.revid}  ({len(doc.sections)} sections)")
        docs.append(doc)
        time.sleep(delay_s)  # be polite to the public API

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(asdict(doc), ensure_ascii=False) + "\n")
    return docs


def load_corpus(path: Path) -> list[Document]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m rag fetch` first.")
    docs = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            raw = json.loads(line)
            raw["sections"] = [Section(**s) for s in raw["sections"]]
            docs.append(Document(**raw))
    return docs
