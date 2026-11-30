import argparse
import json
import os
import re
import threading
import time
import urllib.parse
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests
from requests.adapters import HTTPAdapter

BASE_URL = "https://neet-prep.vercel.app"
DEFAULT_SUBJECTS = ("biology", "physics", "chemistry")
DEFAULT_MODES = ("chapter-wise", "page-wise")

# Provide token via the NEETPREP_SESSION_TOKEN environment variable (e.g. GitHub
# Actions secret) or pass --token on the CLI.
SESSION_TOKEN = ""

HEADERS = {
    "accept": "*/*",
    "accept-language": "en-US,en;q=0.9",
    "cache-control": "no-cache",
    "pragma": "no-cache",
    "rsc": "1",
    "sec-fetch-dest": "empty",
    "sec-fetch-mode": "cors",
    "sec-fetch-site": "same-origin",
    "user-agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/158.0.0.0 Safari/537.36"
    ),
}


def build_session(token: str, pool_size: int = 10) -> requests.Session:
    """Create a configured requests.Session with RSC headers and auth cookie."""
    session = requests.Session()
    session.headers.update(HEADERS)
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    clean_token = (token or "").strip()
    if clean_token and clean_token != "PASTE_YOUR_SESSION_TOKEN_HERE":
        session.cookies.set(
            "__Secure-authjs.session-token",
            clean_token,
            domain="neet-prep.vercel.app",
            path="/",
            secure=True,
        )
    else:
        print("[WARN] No session token provided. Protected routes will fail.")
    return session


def sanitize_slug(name: str, fallback: str = "item") -> str:
    """Convert an arbitrary label into a safe lowercase underscore slug."""
    cleaned = re.sub(r"\s+", " ", (name or "").strip()).lower()
    slug = re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")
    return slug or fallback


def normalize_segments(path_or_url: str) -> List[str]:
    """Extract URL-decoded path segments without stripping literal newlines."""
    raw = path_or_url
    if "://" in raw:
        _, rest = raw.split("://", 1)
        raw = "/" + rest.split("/", 1)[1] if "/" in rest else "/"
    raw = raw.split("#", 1)[0]
    raw = re.sub(r"\?[A-Za-z0-9_]+=.*$", "", raw)
    raw_path = urllib.parse.unquote(raw)
    return [seg for seg in raw_path.split("/") if seg]


def encode_segments(segments: Sequence[str]) -> str:
    """Encode path segments safely (handles spaces, newlines, parentheses)."""
    return "/" + "/".join(urllib.parse.quote(seg, safe="") for seg in segments)


def fetch_rsc(
    session: requests.Session,
    path_or_segments: Sequence[str] | str,
    retries: int = 6,
    timeout: int = 30,
) -> bytes:
    """Fetch a raw Next.js RSC Flight payload (bytes) with retry and backoff."""
    if isinstance(path_or_segments, str):
        path = (
            path_or_segments
            if path_or_segments.startswith("http")
            else encode_segments(normalize_segments(path_or_segments))
        )
    else:
        path = encode_segments(path_or_segments)

    url = path if path.startswith("http") else urllib.parse.urljoin(BASE_URL, path)
    last_err: Optional[Exception] = None

    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, timeout=timeout, allow_redirects=False)
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = resp.headers.get("location", "")
                if "login" in loc.lower() or "auth" in loc.lower() or "signin" in loc.lower():
                    raise RuntimeError(
                        f"Auth redirect ({resp.status_code} -> {loc}). "
                        "Your __Secure-authjs.session-token is expired or invalid."
                    )
                resp = session.get(urllib.parse.urljoin(url, loc), timeout=timeout)
            if resp.status_code in (401, 403):
                raise RuntimeError(
                    f"Unauthorized ({resp.status_code}) on {url}. Update your session token."
                )
            resp.raise_for_status()
            return resp.content
        except Exception as exc:
            last_err = exc
            if "Unauthorized" in str(exc) or "Auth redirect" in str(exc):
                raise
            print(f"[RETRY {attempt}/{retries}] {url} -> {exc}")
            if attempt < retries:
                time.sleep(min(2.0 * attempt, 10.0))

    raise RuntimeError(f"Failed fetching {url}: {last_err}")


_FLIGHT_TEXT_PREFIX = re.compile(rb"^T([0-9a-fA-F]+),")


def parse_rsc_bytes(raw: bytes) -> Tuple[Dict[str, str], List[Any]]:
    """Parse Next.js RSC Flight stream bytes into text chunks and JSON payloads.

    Handles both newline-delimited JSON chunks (`2:[...]`) and length-prefixed
    Flight text chunks (`e:T4e8,<exact UTF-8 bytes>` with no trailing newline).
    """
    text_chunks: Dict[str, str] = {}
    json_items: List[Any] = []
    pos = 0
    total = len(raw)

    while pos < total:
        colon = raw.find(b":", pos)
        if colon == -1:
            break
        chunk_id = raw[pos:colon].decode("ascii", errors="replace").strip()
        rest_start = colon + 1
        match = _FLIGHT_TEXT_PREFIX.match(raw[rest_start : rest_start + 32])
        if match:
            byte_len = int(match.group(1), 16)
            data_start = rest_start + match.end()
            text_chunks[chunk_id] = raw[data_start : data_start + byte_len].decode(
                "utf-8", errors="replace"
            )
            pos = data_start + byte_len
        else:
            nl = raw.find(b"\n", rest_start)
            end = nl if nl != -1 else total
            payload = raw[rest_start:end].decode("utf-8", errors="replace")
            pos = end + 1 if nl != -1 else total
            try:
                json_items.append(json.loads(payload))
            except json.JSONDecodeError:
                continue

    return text_chunks, json_items


def resolve_text_refs(node: Any, text_chunks: Dict[str, str]) -> Any:
    """Resolve `$<chunk_id>` references inside extracted JSON using Flight text chunks."""
    if isinstance(node, str):
        if len(node) >= 2 and node[0] == "$" and not node.startswith("$$"):
            ref_id = node[1:]
            if ref_id in text_chunks:
                return text_chunks[ref_id]
        return node
    if isinstance(node, list):
        return [resolve_text_refs(item, text_chunks) for item in node]
    if isinstance(node, dict):
        return {k: resolve_text_refs(v, text_chunks) for k, v in node.items()}
    return node


def extract_child_links(
    rsc_raw: bytes,
    parent_segments: Sequence[str],
) -> List[Dict[str, Any]]:
    """Extract direct child navigation items (both Card and Link elements).

    Matches any React element dict containing an `href` whose decoded path is
    exactly one segment deeper than `parent_segments`.
    """
    parent_lower = [s.lower() for s in parent_segments]
    children: List[Dict[str, Any]] = []
    seen_segments: set[Tuple[str, ...]] = set()
    _, json_items = parse_rsc_bytes(rsc_raw)

    def walk(node: Any) -> None:
        if isinstance(node, list):
            if (
                len(node) >= 4
                and node[0] == "$"
                and isinstance(node[3], dict)
                and isinstance(node[3].get("href"), str)
            ):
                props = node[3]
                segs = normalize_segments(props["href"])
                if len(segs) == len(parent_lower) + 1 and [
                    s.lower() for s in segs[:-1]
                ] == parent_lower:
                    key = tuple(s.lower() for s in segs)
                    if key not in seen_segments:
                        seen_segments.add(key)
                        data = props.get("data") if isinstance(props.get("data"), dict) else {}
                        name = data.get("name")
                        if not isinstance(name, str) or not name.strip():
                            name = segs[-1]
                        children.append(
                            {
                                "name": re.sub(r"\s+", " ", name).strip(),
                                "segments": segs,
                                "href": encode_segments(segs),
                                "expected_total": data.get("total"),
                            }
                        )
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            for val in node.values():
                walk(val)

    for parsed in json_items:
        walk(parsed)

    return children


def _find_questions_in_node(obj: Any) -> Optional[List[Dict[str, Any]]]:
    """Recursively locate a `questions` list in a parsed RSC JSON object."""
    if isinstance(obj, dict):
        if isinstance(obj.get("questions"), list):
            return obj["questions"]
        for val in obj.values():
            found = _find_questions_in_node(val)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _find_questions_in_node(item)
            if found is not None:
                return found
    return None


def get_questions_from_rsc(rsc_raw: bytes) -> Optional[List[Dict[str, Any]]]:
    """Return the resolved questions list from an RSC response, or None if not a leaf."""
    text_chunks, json_items = parse_rsc_bytes(rsc_raw)
    for item in json_items:
        qs = _find_questions_in_node(item)
        if qs is not None:
            return resolve_text_refs(qs, text_chunks)
    return None


def make_unique_slug(base_slug: str, used_slugs: set[str]) -> str:
    """Ensure filenames within a ZIP archive never collide."""
    if base_slug not in used_slugs:
        used_slugs.add(base_slug)
        return base_slug
    idx = 2
    while f"{base_slug}_{idx}" in used_slugs:
        idx += 1
    unique = f"{base_slug}_{idx}"
    used_slugs.add(unique)
    return unique


def leaf_file_stem(name: str, mode: str) -> str:
    """Format a clean filename stem for a topic or page JSON file."""
    clean = name.strip()
    if mode == "page-wise" and clean.isdigit():
        return f"page_{int(clean):03d}"
    if mode == "page-wise":
        return f"page_{sanitize_slug(clean, 'page')}"
    return sanitize_slug(clean, "topic")


def fetch_leaves_concurrently(
    session: requests.Session,
    leaf_items: List[Dict[str, Any]],
    mode: str,
    workers: int,
    delay: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """Fetch question lists for all leaf cards while preserving site order.

    Returns (extracted_entries, failed_items). Auth errors still abort fast.
    """
    if not leaf_items:
        return [], []

    rate_lock = threading.Lock()
    last_req_time = [0.0]

    def worker(
        index: int, item: Dict[str, Any]
    ) -> Tuple[int, Optional[List[Dict[str, Any]]], Optional[str]]:
        if delay > 0:
            with rate_lock:
                wait = delay - (time.monotonic() - last_req_time[0])
                if wait > 0:
                    time.sleep(wait)
                last_req_time[0] = time.monotonic()

        try:
            rsc = fetch_rsc(session, item["segments"])
            questions = get_questions_from_rsc(rsc)
            if questions is None:
                nested = extract_child_links(rsc, item["segments"])
                if nested:
                    merged: List[Dict[str, Any]] = []
                    for sub in nested:
                        sub_rsc = fetch_rsc(session, sub["segments"])
                        sub_qs = get_questions_from_rsc(sub_rsc)
                        if sub_qs is not None:
                            merged.extend(sub_qs)
                    questions = merged
            if questions is None:
                return index, None, "No questions array found in RSC payload"
            return index, questions, None
        except Exception as exc:
            if "Unauthorized" in str(exc) or "Auth redirect" in str(exc):
                raise
            return index, None, str(exc)

    results: List[Tuple[Optional[List[Dict[str, Any]]], Optional[str]]] = [
        (None, "Not run")
    ] * len(leaf_items)
    max_workers = max(1, min(workers, len(leaf_items)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(worker, idx, item) for idx, item in enumerate(leaf_items)
        ]
        for fut in as_completed(futures):
            idx, qs, err = fut.result()
            results[idx] = (qs, err)

    used_slugs: set[str] = set()
    entries: List[Dict[str, Any]] = []
    failed: List[Dict[str, str]] = []
    for idx, item in enumerate(leaf_items):
        qs, err = results[idx]
        if err is not None or qs is None:
            failed.append(
                {
                    "mode": mode,
                    "name": item["name"],
                    "href": item["href"],
                    "error": err or "Unknown error",
                }
            )
            continue

        stem = make_unique_slug(leaf_file_stem(item["name"], mode), used_slugs)
        entries.append(
            {
                "slug": stem,
                "name": item["name"],
                "href": item["href"],
                "expected_total": item.get("expected_total"),
                "questions": qs,
            }
        )
    return entries, failed


def write_entries_to_zip(
    zf: zipfile.ZipFile,
    arc_prefix: str,
    entries: List[Dict[str, Any]],
) -> Tuple[int, int, int, List[Dict[str, Any]]]:
    """Stream extracted JSON entries into an open subject ZIP archive."""
    total_questions = 0
    mismatches = 0
    manifest_items: List[Dict[str, Any]] = []

    for idx, e in enumerate(entries):
        q_count = len(e["questions"])
        expected = e.get("expected_total")
        total_questions += q_count
        if expected is not None and q_count != expected:
            mismatches += 1
        rel_file = f"{arc_prefix}/{e['slug']}.json"
        zf.writestr(rel_file, json.dumps(e["questions"], indent=2, ensure_ascii=False))
        manifest_items.append(
            {
                "order": idx + 1,
                "file": rel_file,
                "name": e["name"],
                "expected_total": expected,
                "question_count": q_count,
            }
        )

    return len(entries), total_questions, mismatches, manifest_items


def read_existing_subject_stats(zip_path: Path, subject: str) -> Optional[Dict[str, Any]]:
    """Read summary stats from an existing subject ZIP if valid."""
    if not zip_path.exists() or zip_path.stat().st_size == 0:
        return None
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            manifest_name = f"{subject}/manifest.json"
            if manifest_name not in zf.namelist():
                return None
            data = json.loads(zf.read(manifest_name).decode("utf-8"))
            return {
                "subject": subject,
                "zip_path": str(zip_path),
                "json_extracted": data.get("json_extracted", 0),
                "json_failed": data.get("json_failed", 0),
                "total_questions": data.get("total_questions", 0),
                "count_mismatches": data.get("count_mismatches", 0),
                "failed_items": data.get("failed_items", []),
                "skipped": True,
            }
    except (zipfile.BadZipFile, json.JSONDecodeError, KeyError):
        return None


def matches_filter(name: str, filters: Optional[Sequence[str]]) -> bool:
    """Case-insensitive whitespace-normalized filter matching."""
    if not filters:
        return True
    norm = re.sub(r"\s+", " ", name).strip().lower()
    return norm in {re.sub(r"\s+", " ", f).strip().lower() for f in filters}


def scrape_chapter_wise_into_zip(
    session: requests.Session,
    zf: zipfile.ZipFile,
    subject: str,
    unit_filters: Optional[Sequence[str]],
    chapter_filters: Optional[Sequence[str]],
    workers: int,
    delay: float,
) -> Dict[str, Any]:
    """Crawl <subject>/chapter-wise and write JSONs directly into the subject ZIP."""
    root_segs = [subject, "chapter-wise"]
    unit_cards = extract_child_links(fetch_rsc(session, root_segs), root_segs)
    if not unit_cards:
        raise RuntimeError(
            f"No unit cards found at /{subject}/chapter-wise. Check your session token."
        )

    print(f"[{subject}/chapter-wise] Found {len(unit_cards)} units")
    extracted = failed_count = total_questions = mismatches = 0
    sections: List[Dict[str, Any]] = []
    failed_items: List[Dict[str, str]] = []

    for unit in unit_cards:
        if not matches_filter(unit["name"], unit_filters):
            continue

        unit_slug = sanitize_slug(unit["name"], "unit")
        try:
            unit_rsc = fetch_rsc(session, unit["segments"])
            chapter_cards = extract_child_links(unit_rsc, unit["segments"])
        except Exception as exc:
            if "Unauthorized" in str(exc) or "Auth redirect" in str(exc):
                raise
            failed_count += 1
            failed_items.append(
                {
                    "mode": "chapter-wise",
                    "name": unit["name"],
                    "href": unit["href"],
                    "error": str(exc),
                }
            )
            print(f"  [FAIL] Unit '{unit['name']}': {exc}")
            continue

        print(f"  [UNIT] {unit['name']} -> {len(chapter_cards)} chapters")
        for chapter in chapter_cards:
            if not matches_filter(chapter["name"], chapter_filters):
                continue

            ch_slug = sanitize_slug(chapter["name"], "chapter")
            try:
                ch_rsc = fetch_rsc(session, chapter["segments"])
                direct_qs = get_questions_from_rsc(ch_rsc)
                if direct_qs is not None:
                    entries = [
                        {
                            "slug": ch_slug,
                            "name": chapter["name"],
                            "href": chapter["href"],
                            "expected_total": chapter.get("expected_total"),
                            "questions": direct_qs,
                        }
                    ]
                    ch_failed: List[Dict[str, str]] = []
                else:
                    topic_cards = extract_child_links(ch_rsc, chapter["segments"])
                    entries, ch_failed = fetch_leaves_concurrently(
                        session, topic_cards, "chapter-wise", workers=workers, delay=delay
                    )
            except Exception as exc:
                if "Unauthorized" in str(exc) or "Auth redirect" in str(exc):
                    raise
                failed_count += 1
                failed_items.append(
                    {
                        "mode": "chapter-wise",
                        "name": f"{unit['name']} / {chapter['name']}",
                        "href": chapter["href"],
                        "error": str(exc),
                    }
                )
                print(f"    [FAIL] Chapter '{chapter['name']}': {exc}")
                continue

            arc_prefix = f"{subject}/chapter-wise/{unit_slug}/{ch_slug}"
            f_count, q_count, mm_count, manifest_items = write_entries_to_zip(
                zf, arc_prefix, entries
            )
            extracted += f_count
            failed_count += len(ch_failed)
            total_questions += q_count
            mismatches += mm_count
            failed_items.extend(ch_failed)
            sections.append(
                {
                    "mode": "chapter-wise",
                    "unit": unit["name"],
                    "chapter": chapter["name"],
                    "json_extracted": f_count,
                    "json_failed": len(ch_failed),
                    "total_questions": q_count,
                    "count_mismatches": mm_count,
                    "items": manifest_items,
                }
            )
            warn = f" | failed={len(ch_failed)}" if ch_failed else ""
            mm_warn = f" | mismatches={mm_count}" if mm_count else ""
            print(
                f"    [CH] {chapter['name']} | extracted={f_count} | "
                f"questions={q_count}{warn}{mm_warn}"
            )

    return {
        "json_extracted": extracted,
        "json_failed": failed_count,
        "total_questions": total_questions,
        "count_mismatches": mismatches,
        "sections": sections,
        "failed_items": failed_items,
    }


def scrape_page_wise_into_zip(
    session: requests.Session,
    zf: zipfile.ZipFile,
    subject: str,
    class_filters: Optional[Sequence[str]],
    workers: int,
    delay: float,
) -> Dict[str, Any]:
    """Crawl <subject>/page-wise and write JSONs directly into the subject ZIP."""
    root_segs = [subject, "page-wise"]
    class_cards = extract_child_links(fetch_rsc(session, root_segs), root_segs)
    if not class_cards:
        raise RuntimeError(
            f"No class/edition links found at /{subject}/page-wise. Check your session token."
        )

    print(
        f"[{subject}/page-wise] Found {len(class_cards)} editions: "
        f"{[c['name'] for c in class_cards]}"
    )
    extracted = failed_count = total_questions = mismatches = 0
    sections: List[Dict[str, Any]] = []
    failed_items: List[Dict[str, str]] = []

    for cls in class_cards:
        if not matches_filter(cls["name"], class_filters):
            continue

        cls_slug = sanitize_slug(cls["name"], "class")
        try:
            cls_rsc = fetch_rsc(session, cls["segments"])
            page_cards = extract_child_links(cls_rsc, cls["segments"])
        except Exception as exc:
            if "Unauthorized" in str(exc) or "Auth redirect" in str(exc):
                raise
            failed_count += 1
            failed_items.append(
                {
                    "mode": "page-wise",
                    "name": cls["name"],
                    "href": cls["href"],
                    "error": str(exc),
                }
            )
            print(f"  [FAIL] Edition '{cls['name']}': {exc}")
            continue

        print(f"  [CLASS] {cls['name']} -> {len(page_cards)} pages")
        entries, cls_failed = fetch_leaves_concurrently(
            session, page_cards, "page-wise", workers=workers, delay=delay
        )
        arc_prefix = f"{subject}/page-wise/{cls_slug}"
        f_count, q_count, mm_count, manifest_items = write_entries_to_zip(
            zf, arc_prefix, entries
        )
        extracted += f_count
        failed_count += len(cls_failed)
        total_questions += q_count
        mismatches += mm_count
        failed_items.extend(cls_failed)
        sections.append(
            {
                "mode": "page-wise",
                "class_year": cls["name"],
                "json_extracted": f_count,
                "json_failed": len(cls_failed),
                "total_questions": q_count,
                "count_mismatches": mm_count,
                "items": manifest_items,
            }
        )
        warn = f" | failed={len(cls_failed)}" if cls_failed else ""
        mm_warn = f" | mismatches={mm_count}" if mm_count else ""
        print(
            f"  [ED] {cls['name']} | extracted={f_count} | "
            f"questions={q_count}{warn}{mm_warn}"
        )

    return {
        "json_extracted": extracted,
        "json_failed": failed_count,
        "total_questions": total_questions,
        "count_mismatches": mismatches,
        "sections": sections,
        "failed_items": failed_items,
    }


def scrape_subject(
    session: requests.Session,
    subject: str,
    modes: Sequence[str],
    out_root: Path,
    units: Optional[Sequence[str]],
    chapters: Optional[Sequence[str]],
    workers: int,
    delay: float,
    overwrite: bool,
) -> Dict[str, Any]:
    """Build a single <out_root>/<subject>.zip containing all requested modes."""
    out_root.mkdir(parents=True, exist_ok=True)
    zip_path = out_root / f"{subject}.zip"

    if not overwrite:
        existing = read_existing_subject_stats(zip_path, subject)
        if existing is not None:
            print(f"[SKIP] {zip_path} already exists")
            return existing

    tmp_path = zip_path.with_suffix(".zip.tmp")
    extracted = failed_count = total_questions = mismatches = 0
    sections: List[Dict[str, Any]] = []
    failed_items: List[Dict[str, str]] = []

    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if "chapter-wise" in modes:
            cw = scrape_chapter_wise_into_zip(
                session=session,
                zf=zf,
                subject=subject,
                unit_filters=units,
                chapter_filters=chapters,
                workers=workers,
                delay=delay,
            )
            extracted += cw["json_extracted"]
            failed_count += cw["json_failed"]
            total_questions += cw["total_questions"]
            mismatches += cw["count_mismatches"]
            sections.extend(cw["sections"])
            failed_items.extend(cw["failed_items"])

        if "page-wise" in modes:
            pw = scrape_page_wise_into_zip(
                session=session,
                zf=zf,
                subject=subject,
                class_filters=units,
                workers=workers,
                delay=delay,
            )
            extracted += pw["json_extracted"]
            failed_count += pw["json_failed"]
            total_questions += pw["total_questions"]
            mismatches += pw["count_mismatches"]
            sections.extend(pw["sections"])
            failed_items.extend(pw["failed_items"])

        manifest = {
            "subject": subject,
            "zip_name": zip_path.name,
            "modes": list(modes),
            "json_extracted": extracted,
            "json_failed": failed_count,
            "total_questions": total_questions,
            "count_mismatches": mismatches,
            "failed_items": failed_items,
            "sections": sections,
        }
        zf.writestr(
            f"{subject}/manifest.json",
            json.dumps(manifest, indent=2, ensure_ascii=False),
        )

    tmp_path.replace(zip_path)
    print(
        f"[ZIP] {zip_path} | extracted={extracted} | failed={failed_count} | "
        f"questions={total_questions} | mismatches={mismatches}"
    )
    return {
        "subject": subject,
        "zip_path": str(zip_path),
        "json_extracted": extracted,
        "json_failed": failed_count,
        "total_questions": total_questions,
        "count_mismatches": mismatches,
        "failed_items": failed_items,
        "skipped": False,
    }


def build_markdown_summary(stats: List[Dict[str, Any]]) -> str:
    """Format a Markdown extraction summary for GitHub Releases and Job Summaries."""
    total_ext = sum(s["json_extracted"] for s in stats)
    total_fail = sum(s["json_failed"] for s in stats)
    total_q = sum(s["total_questions"] for s in stats)
    total_mm = sum(s["count_mismatches"] for s in stats)

    lines = [
        "## NeetPrep Extraction Summary",
        "",
        "| Subject | Archive | JSON Extracted | JSON Failed | Total Questions | Count Mismatches |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for s in stats:
        zip_name = Path(s["zip_path"]).name
        note = " (skipped)" if s.get("skipped") else ""
        lines.append(
            f"| {s['subject']}{note} | `{zip_name}` | {s['json_extracted']} | "
            f"{s['json_failed']} | {s['total_questions']} | {s['count_mismatches']} |"
        )
    lines.append(
        f"| **Total** | **{len(stats)} ZIP(s)** | **{total_ext}** | "
        f"**{total_fail}** | **{total_q}** | **{total_mm}** |"
    )

    all_failed = [
        (s["subject"], item) for s in stats for item in s.get("failed_items", [])
    ]
    if all_failed:
        lines.extend(
            [
                "",
                f"<details><summary>Failed JSON items ({len(all_failed)})</summary>",
                "",
            ]
        )
        for subj, item in all_failed:
            lines.append(
                f"- `{subj}` [{item.get('mode')}] `{item.get('name')}` "
                f"(`{item.get('href')}`): {item.get('error')}"
            )
        lines.extend(["", "</details>"])

    return "\n".join(lines) + "\n"


def expand_list_arg(
    raw_values: Optional[Sequence[str]],
    valid_choices: Optional[Sequence[str]] = None,
    split_whitespace: bool = False,
) -> Optional[List[str]]:
    """Expand comma-separated (and optionally whitespace-separated) CLI arguments."""
    if not raw_values:
        return None
    items: List[str] = []
    for raw in raw_values:
        parts = re.split(r"[,\s]+", raw) if split_whitespace else raw.split(",")
        for part in parts:
            cleaned = part.strip()
            if cleaned:
                items.append(cleaned)
    if valid_choices is not None:
        valid_set = set(valid_choices)
        invalid = [item for item in items if item not in valid_set]
        if invalid:
            raise SystemExit(
                f"Invalid value(s): {', '.join(invalid)}. Choose from: {', '.join(valid_choices)}"
            )
    return items or None


def normalize_token(raw_token: str) -> str:
    """Strip whitespace and accidental cookie-name prefix from a session token."""
    token = (raw_token or "").strip()
    prefix = "__Secure-authjs.session-token="
    if token.startswith(prefix):
        token = token[len(prefix) :].strip()
    return token


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download NeetPrep questions into one ZIP per subject (biology/physics/chemistry)."
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=list(DEFAULT_SUBJECTS),
        help="Subjects to download (space or comma separated; default: all 3).",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=list(DEFAULT_MODES),
        help="Modes to download (space or comma separated; default: chapter-wise page-wise).",
    )
    parser.add_argument(
        "--units",
        nargs="+",
        default=None,
        help="Optional filter for chapter-wise units or page-wise editions (e.g. '11-22' or 'human physiology').",
    )
    parser.add_argument(
        "--chapters",
        nargs="+",
        default=None,
        help="Optional filter for chapter-wise chapters (e.g. 'locomotion and movement').",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("downloads"),
        help="Output directory (default: downloads).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Concurrent leaf requests per chapter/edition (default: 4).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.05,
        help="Minimum interval in seconds between concurrent requests (default: 0.05).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download even if the target subject ZIP already exists.",
    )
    parser.add_argument(
        "--summary-file",
        type=Path,
        default=None,
        help="Optional Markdown file path to write the extraction summary.",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("NEETPREP_SESSION_TOKEN", SESSION_TOKEN),
        help="Override __Secure-authjs.session-token value.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    token = normalize_token(args.token)
    if not token or token == "PASTE_YOUR_SESSION_TOKEN_HERE":
        raise SystemExit(
            "Error: Missing session token. Set NEETPREP_SESSION_TOKEN or pass --token."
        )

    subjects = expand_list_arg(args.subjects, DEFAULT_SUBJECTS, split_whitespace=True) or list(
        DEFAULT_SUBJECTS
    )
    modes = expand_list_arg(args.modes, DEFAULT_MODES, split_whitespace=True) or list(
        DEFAULT_MODES
    )
    units = expand_list_arg(args.units)
    chapters = expand_list_arg(args.chapters)

    session = build_session(token, pool_size=max(8, args.workers * 2))

    subject_stats: List[Dict[str, Any]] = []
    for subject in subjects:
        stats = scrape_subject(
            session=session,
            subject=subject,
            modes=modes,
            out_root=args.out,
            units=units,
            chapters=chapters,
            workers=args.workers,
            delay=args.delay,
            overwrite=args.overwrite,
        )
        subject_stats.append(stats)

    total_ext = sum(s["json_extracted"] for s in subject_stats)
    total_fail = sum(s["json_failed"] for s in subject_stats)
    total_q = sum(s["total_questions"] for s in subject_stats)
    total_mm = sum(s["count_mismatches"] for s in subject_stats)

    print("\n=== Extraction Summary ===")
    for s in subject_stats:
        print(
            f"  {s['subject']:<10} | extracted={s['json_extracted']} | "
            f"failed={s['json_failed']} | questions={s['total_questions']} | "
            f"mismatches={s['count_mismatches']} | zip={s['zip_path']}"
        )
    print(
        f"  {'TOTAL':<10} | extracted={total_ext} | failed={total_fail} | "
        f"questions={total_q} | mismatches={total_mm}"
    )

    md_summary = build_markdown_summary(subject_stats)
    if args.summary_file is not None:
        args.summary_file.parent.mkdir(parents=True, exist_ok=True)
        args.summary_file.write_text(md_summary, encoding="utf-8")

    gh_summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_summary_path:
        with open(gh_summary_path, "a", encoding="utf-8") as fh:
            fh.write(md_summary)


if __name__ == "__main__":
    main()
