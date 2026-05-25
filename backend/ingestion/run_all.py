import sys
from pathlib import Path

# add project root to path
ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from backend.ingestion.ingest_github import fetch_issues, save_docs as save_github
from backend.ingestion.ingest_reddit import fetch_reddit, save_docs as save_reddit


def run_all():
    print("Running GitHub ingestion...")
    github_docs = fetch_issues()
    save_github(github_docs)

    print("Running Reddit ingestion...")
    reddit_docs = fetch_reddit()
    save_reddit(reddit_docs)


if __name__ == "__main__":
    run_all()