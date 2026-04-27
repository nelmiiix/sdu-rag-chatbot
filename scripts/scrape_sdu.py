"""
SDU Website Scraper
Crawls sdu.edu.kz and saves all text content into the documents/ folder.
Run once before starting the chatbot:  python scripts/scrape_sdu.py
"""

import time
import re
from pathlib import Path
from urllib.parse import urljoin, urlparse

try:
    import requests
    from bs4 import BeautifulSoup
except ImportError:
    print("Install deps first:  pip install requests beautifulsoup4")
    raise

# ── Config ────────────────────────────────────────────────────────────────────

START_URLS = [
    "https://sdu.edu.kz/",
    "https://sdu.edu.kz/about/",
    "https://sdu.edu.kz/admissions/",
    "https://sdu.edu.kz/academics/",
    "https://sdu.edu.kz/schools/",
    "https://sdu.edu.kz/research/",
    "https://sdu.edu.kz/student-life/",
    "https://sdu.edu.kz/international/",
    "https://sdu.edu.kz/contacts/",
    "https://sdu.edu.kz/scholarships/",
    "https://sdu.edu.kz/dormitory/",
    "https://sdu.edu.kz/library/",
]

BASE_DOMAIN  = "sdu.edu.kz"
MAX_PAGES    = 60          # how many pages to crawl max
DELAY        = 0.8         # seconds between requests (be polite)
OUTPUT_DIR   = Path(__file__).parent.parent / "documents" / "sdu_website"
MIN_TEXT_LEN = 100         # skip pages with very little text

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; SDU-RAG-Bot/1.0; research project)"
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def clean_text(soup):
    for tag in soup(["script", "style", "nav", "footer", "header",
                      "aside", "noscript", "meta", "link"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [l.strip() for l in text.splitlines()]
    lines = [l for l in lines if l]
    return "\n".join(lines)


def safe_filename(url):
    parsed = urlparse(url)
    path   = parsed.path.strip("/").replace("/", "_") or "index"
    path   = re.sub(r"[^\w\-_]", "_", path)
    return f"{path}.txt"


def is_same_domain(url):
    return BASE_DOMAIN in urlparse(url).netloc


def normalize(url):
    parsed = urlparse(url)
    return parsed._replace(fragment="").geturl().rstrip("/")


# ── Crawler ───────────────────────────────────────────────────────────────────

def crawl():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    visited = set()
    queue   = list(dict.fromkeys(normalize(u) for u in START_URLS))
    saved   = 0

    print(f"Starting crawl of sdu.edu.kz — max {MAX_PAGES} pages\n")

    session = requests.Session()
    session.headers.update(HEADERS)

    while queue and len(visited) < MAX_PAGES:
        url = queue.pop(0)
        url = normalize(url)

        if url in visited:
            continue
        visited.add(url)

        try:
            resp = session.get(url, timeout=10)
            if resp.status_code != 200:
                print(f"  ✗ {resp.status_code}  {url}")
                continue
            if "text/html" not in resp.headers.get("Content-Type", ""):
                continue
        except Exception as e:
            print(f"  ✗ Error fetching {url}: {e}")
            continue

        soup = BeautifulSoup(resp.text, "html.parser")
        title = soup.title.string.strip() if soup.title else url
        text  = clean_text(soup)

        if len(text) >= MIN_TEXT_LEN:
            fname    = safe_filename(url)
            out_path = OUTPUT_DIR / fname
            out_path.write_text(f"SOURCE: {url}\nTITLE: {title}\n\n{text}",
                                 encoding="utf-8")
            saved += 1
            print(f"  ✓ [{saved:02d}] {title[:60]}  ({len(text)} chars)")
        else:
            print(f"  – Skipped (too short): {url}")

        # Discover new links
        for a in soup.find_all("a", href=True):
            href = urljoin(url, a["href"])
            href = normalize(href)
            if is_same_domain(href) and href not in visited and href not in queue:
                queue.append(href)

        time.sleep(DELAY)

    print(f"\nDone! Saved {saved} pages to {OUTPUT_DIR}")
    print("Next: delete vector_store.json and restart python backend/app.py")


if __name__ == "__main__":
    crawl()
