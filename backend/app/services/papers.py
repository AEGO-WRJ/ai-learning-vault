import re
from hashlib import sha256
from xml.etree import ElementTree
import httpx
from fastapi import HTTPException
from .ai import Output
from .network import http_client


class Pick(Output):
    candidate_id: str
    why_worth_reading: str
    where_to_start: str


class Selection(Output):
    picks: list[Pick]


ARXIV = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf)/|arxiv:\s*)(\d{4}\.\d{4,5})(?:v\d+)?", re.I
)


def digest_candidates(title, text, sid):
    candidates = []
    for line in text.splitlines():
        match = ARXIV.search(line)
        link = re.search(r"\[([^\]]+)\]\((https?://[^\s)]+)\)", line)
        if match:
            key = match[1]
            label = re.sub(
                r"^[\s#*\-\[]+|[\s(:\[\]-]+$",
                "",
                line[: match.start()].replace("https://", ""),
            )
            url = f"https://arxiv.org/abs/{key}"
        elif link:
            label, url = link.groups()
            key = "digest-" + sha256(url.encode()).hexdigest()[:20]
        else:
            continue
        candidates.append(
            dict(
                candidate_id=key,
                title=link[1] if link else label or key,
                abstract="",
                authors="",
                date="",
                channels=[title],
                source_id=sid,
                url=url,
            )
        )
    return candidates


def fetch(preferences):
    translations = {
        "具身智能": "embodied intelligence",
        "VLA 架构": "vision language action",
        "推理基础设施": "efficient inference",
        "训练": "robot learning",
        "数据与预处理": "robot data",
    }
    terms = [
        translations.get(x, x).replace('"', "")
        for x in preferences["focus_directions"] + preferences["target_teams"]
        if x.strip()
    ]
    query = " OR ".join(f'all:"{t}"' for t in terms) or "cat:cs.RO"
    try:
        with http_client(preferences) as client:
            r = client.get(
                "https://export.arxiv.org/api/query",
                params=dict(
                    search_query=query,
                    sortBy="submittedDate",
                    sortOrder="descending",
                    max_results=24,
                ),
            )
        r.raise_for_status()
        feed = ElementTree.fromstring(r.content)
    except (httpx.HTTPError, ElementTree.ParseError) as exc:
        raise HTTPException(502, "arXiv 检索失败：" + str(exc)) from exc
    a = "{http://www.w3.org/2005/Atom}"
    results = []
    for e in feed.findall(a + "entry"):
        url = e.findtext(a + "id", "")
        match = ARXIV.search(url)
        if match:
            results.append(
                dict(
                    candidate_id=match[1],
                    title=" ".join(e.findtext(a + "title", "").split()),
                    abstract=e.findtext(a + "summary", "").strip(),
                    authors=", ".join(
                        n.text or "" for n in e.findall(a + "author/" + a + "name")
                    ),
                    date=e.findtext(a + "published", "")[:10],
                    channels=["arXiv"],
                    url=url.replace("http:", "https:"),
                )
            )
    return results


def merge(candidates):
    result = {}
    titles = {}
    for item in candidates:
        key = item["candidate_id"]
        title_key = re.sub(r"[\W_]+", "", item["title"].casefold())
        if key.startswith("digest-"):
            key = titles.get(title_key, key)
        if key in result:
            result[key]["channels"] = list(
                dict.fromkeys(result[key]["channels"] + item["channels"])
            )
            if item.get("source_id"):
                result[key]["digest_source_id"] = item["source_id"]
        else:
            result[key] = item.copy()
        titles[title_key] = key
    return result
