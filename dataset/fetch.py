"""Download every match of the last finished Premier League seasons, one compressed file per match."""
import argparse
import gzip
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

API = "https://footballapi.pulselive.com/football"
RAW = Path(__file__).parent.parent / "data" / "raw"
WORKERS = 6
RETRIES = 5
RETRY_STATUS = {429, 500, 502, 503, 504}


class Client:
    def __init__(self, per_second):
        self.gap = 1 / per_second
        self.next_at = 0.0
        self.lock = threading.Lock()

    def _wait_for_turn(self):
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_at)
            self.next_at = start + self.gap
        time.sleep(start - now)

    def get(self, path, missing_ok=False):
        request = urllib.request.Request(
            f"{API}/{path}", headers={"User-Agent": "tiny-football-gpt/0.1", "Accept-Encoding": "gzip"}
        )
        for attempt in range(RETRIES):
            self._wait_for_turn()
            wait = 2**attempt
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    body = response.read()
                    if response.headers.get("Content-Encoding") == "gzip":
                        body = gzip.decompress(body)
                    return json.loads(body)
            except urllib.error.HTTPError as error:
                if error.code == 404 and missing_ok:
                    return None
                if error.code not in RETRY_STATUS or attempt == RETRIES - 1:
                    raise
                retry_after = error.headers.get("Retry-After", "")
                wait = int(retry_after) if retry_after.isdigit() else wait
            except (OSError, EOFError, ValueError):
                if attempt == RETRIES - 1:
                    raise
            time.sleep(wait)


def finished_seasons(client, count):
    seasons = client.get("competitions/1/compseasons?page=0&pageSize=100")["content"]
    finished = []
    for season in seasons:
        season_id = int(season["id"])
        unfinished = client.get(f"fixtures?comps=1&compSeasons={season_id}&page=0&pageSize=1&statuses=U,L")
        if unfinished["pageInfo"]["numEntries"] == 0:
            finished.append((season_id, season["label"].replace("/", "-")))
        if len(finished) == count:
            break
    return finished


def season_matches(client, season_id):
    ids, page = [], 0
    while True:
        result = client.get(
            f"fixtures?comps=1&compSeasons={season_id}&page={page}&pageSize=100&sort=asc&statuses=C"
        )
        ids += [int(match["id"]) for match in result["content"]]
        page += 1
        if page >= result["pageInfo"]["numPages"]:
            return ids


def save_match(client, match_id, path):
    match = {
        "fixture": client.get(f"fixtures/{match_id}"),
        "timeline": client.get(f"fixtures/{match_id}/textstream/EN?pageSize=500&sort=asc", missing_ok=True),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_bytes(gzip.compress(json.dumps(match, ensure_ascii=False).encode()))
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seasons", type=int, default=5, help="how many finished seasons")
    parser.add_argument("--limit", type=int, help="matches per season, for a quick trial")
    parser.add_argument("--per-second", type=float, default=3, help="request limit")
    args = parser.parse_args()

    client = Client(args.per_second)
    todo = []
    for season_id, label in finished_seasons(client, args.seasons):
        ids = season_matches(client, season_id)[: args.limit]
        missing = [(i, RAW / label / f"{i}.json.gz") for i in ids]
        missing = [(i, path) for i, path in missing if not path.exists()]
        print(f"{label}: {len(ids)} matches, {len(missing)} to fetch", flush=True)
        todo += missing

    failed = []
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = {pool.submit(save_match, client, match_id, path): match_id for match_id, path in todo}
        for done, job in enumerate(as_completed(jobs), 1):
            error = job.exception()
            if error:
                failed.append(jobs[job])
                print(f"match {jobs[job]} failed: {error}", flush=True)
                if isinstance(error, urllib.error.HTTPError) and error.code in (401, 403):
                    pool.shutdown(cancel_futures=True)
                    raise SystemExit("The feed refused the request, stopped.")
            if done % 100 == 0 or done == len(todo):
                print(f"{done}/{len(todo)}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} matches failed, run again to retry them.")


if __name__ == "__main__":
    main()
