"""Targeted Google News RSS ingestion for Sugar, Brazil CS, India export policy, Thailand, and Ethanol parity."""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET
import pandas as pd
import requests

from config import NEWS_PARQUET, NEWS_QUERIES, RAW_NEWS_DIR

RSS_BASE = "https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"


def _parse_pub_date(raw: str | None) -> str:
    if not raw:
        return datetime.now(timezone.utc).isoformat()
    try:
        return parsedate_to_datetime(raw).astimezone(timezone.utc).isoformat()
    except Exception:
        return datetime.now(timezone.utc).isoformat()


def fetch_news() -> pd.DataFrame:
    RAW_NEWS_DIR.mkdir(parents=True, exist_ok=True)
    existing = pd.read_parquet(NEWS_PARQUET) if NEWS_PARQUET.exists() else pd.DataFrame()

    rows = []
    headers = {"User-Agent": "Mozilla/5.0 (compatible; SugarDeskResearch/1.0)"}
    for query in NEWS_QUERIES:
        url = RSS_BASE.format(q=quote_plus(query))
        try:
            r = requests.get(url, headers=headers, timeout=20)
            r.raise_for_status()
            root = ET.fromstring(r.content)
        except Exception as exc:
            print(f"[news] ! query failed '{query}': {exc}")
            continue

        for item in root.findall("./channel/item")[:15]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_raw = item.findtext("pubDate")
            source_el = item.find("source")
            source = source_el.text.strip() if source_el is not None and source_el.text else ""
            if not title:
                continue
            uid = hashlib.sha256(f"{title}|{source}".encode("utf-8")).hexdigest()[:16]
            rows.append({
                "id": uid,
                "query": query,
                "title": title,
                "source": source,
                "link": link,
                "published_utc": _parse_pub_date(pub_raw),
                "ingested_at_utc": datetime.now(timezone.utc).isoformat(),
            })

    if not rows:
        print("[news] No RSS headlines fetched; keeping existing file if present.")
        return existing

    new_df = pd.DataFrame(rows)
    if not existing.empty:
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    combined = combined.sort_values("published_utc", ascending=False).drop_duplicates(subset=["id"], keep="first")
    # Keep last 500 headlines to avoid unbounded bloat
    combined = combined.head(500).reset_index(drop=True)
    combined.to_parquet(NEWS_PARQUET, index=False)
    print(f"[news] Saved {len(combined)} deduplicated headlines to {NEWS_PARQUET}")
    return combined


def main() -> None:
    fetch_news()


if __name__ == "__main__":
    main()
