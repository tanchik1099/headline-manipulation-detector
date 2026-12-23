"""Collect unlabelled RSS headlines for independent annotation."""
import csv
import argparse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

FEEDS = {
    "Lenta.ru": "https://lenta.ru/rss/news",
    "РИА Новости": "https://ria.ru/export/rss2/archive/index.xml",
    "РБК": "https://rssexport.rbc.ru/rbcnews/news/30/full.rss",
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/external_candidates.csv"))
    args = parser.parse_args()
    rows, seen = [], set()
    for source, url in FEEDS.items():
        try:
            request = urllib.request.Request(url, headers={"User-Agent":"Academic headline research/1.0"})
            with urllib.request.urlopen(request, timeout=30) as response:
                root = ET.fromstring(response.read(5_000_000))
            count = 0
            for item in root.findall(".//item"):
                headline = " ".join((item.findtext("title") or "").split())
                link = (item.findtext("link") or "").strip()
                date = (item.findtext("pubDate") or "").strip()
                key = headline.casefold()
                if not headline or not link.startswith(("https://","http://")) or not date or key in seen:
                    continue
                seen.add(key)
                rows.append(dict(headline=headline,source=source,url=link,date=date,label=""))
                count += 1
            print(source, count)
        except Exception as exc:
            print(source, "ERROR:", exc)
    if not rows:
        raise SystemExit("No headlines collected")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["headline","source","url","date","label"])
        writer.writeheader()
        writer.writerows(rows)
    print("Collected",len(rows),"unlabelled headlines:",args.output)

if __name__=="__main__":
    main()
