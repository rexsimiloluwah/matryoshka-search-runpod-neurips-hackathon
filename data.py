"""Download NeurIPS accepted papers from neurips.cc and clean them.

Writes data/neurips_<year>.jsonl with one paper per line. The 2024 and
2025 files include abstracts; the 2026 file has titles and topics only.
"""

from __future__ import annotations

import json

import httpx

from common import load_config, project_path, track_gpu_time


def fetch_year(url_template: str, year: int) -> list[dict]:
    """Download one year's papers from the NeurIPS virtual site.

    Args:
        url_template: URL with a {year} placeholder.
        year: Conference year.

    Returns:
        The raw event records, one per poster or oral.
    """
    response = httpx.get(
        url_template.format(year=year),
        timeout=180,
        follow_redirects=True,
    )
    response.raise_for_status()
    return response.json()["results"]


def clean_papers(rows: list[dict], year: int) -> list[dict]:
    """Turn raw event records into one clean record per paper.

    Orals also appear as posters, so papers are de-duplicated by title.

    Args:
        rows: Raw records from fetch_year.
        year: Conference year, stored on each paper.

    Returns:
        Papers with id, year, title, abstract, authors, topic and url.
    """
    seen = set()
    papers = []
    for row in rows:
        title = " ".join((row.get("name") or "").split())
        if not title or title.lower() in seen:
            continue
        seen.add(title.lower())

        # Prefer the OpenReview page; fall back to the virtual site
        url = row.get("paper_url") or ""
        if not url.startswith("http"):
            url = "https://neurips.cc" + (row.get("virtualsite_url") or "")

        authors = [
            author.get("fullname", "")
            for author in row.get("authors") or []
            if isinstance(author, dict)
        ]
        papers.append({
            "id": f"{year}-{row.get('id')}",
            "year": year,
            "title": title,
            "abstract": " ".join((row.get("abstract") or "").split()),
            "authors": authors,
            "topic": (row.get("topic") or "").replace("->", " › "),
            "url": url,
        })
    return papers


def main() -> None:
    """Download every year the experiments and the demo need."""
    config = load_config()
    data = config["data"]
    years = sorted({data["train_year"], data["test_year"], *data["demo_years"]})

    with track_gpu_time(config, "download papers"):
        for year in years:
            papers = clean_papers(fetch_year(data["url"], year), year)
            path = project_path(config, "data") / f"neurips_{year}.jsonl"
            path.write_text("\n".join(json.dumps(p) for p in papers) + "\n")
            with_abstract = sum(1 for p in papers if p["abstract"])
            print(f"{year}: {len(papers)} papers, {with_abstract} abstracts")


if __name__ == "__main__":
    main()
