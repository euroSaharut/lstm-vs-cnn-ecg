"""Part 1, step 1: download only what we need from the PTB-XL S3 mirror (~600 MB).

  - ptbxl_database.csv : one row per ECG (diagnosis codes, fold, file name)
  - scp_statements.csv : what each diagnosis code means and its superclass
  - records100/        : the 100 Hz signals (skip records500/, which is 5x bigger)

The mirror is a public S3 bucket, so we list its files over plain HTTPS and download
them in parallel. Files that are already complete (same size) are skipped, so the
script can be stopped and re-run safely.

Run:  .\\.venv\\Scripts\\python.exe src\\download_data.py
"""
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config  # noqa: E402

S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
WORKERS = 32


def make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=8, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=WORKERS))
    return s


def list_bucket(session, mirror: str, prefix: str) -> list[tuple[str, int]]:
    """Return (key, size) for every file under prefix (S3 ListObjectsV2, 1000 per page)."""
    files, token = [], None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        r = session.get(mirror + "/", params=params, timeout=60)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for c in root.findall("s3:Contents", S3_NS):
            key = c.find("s3:Key", S3_NS).text
            if not key.endswith("/"):
                files.append((key, int(c.find("s3:Size", S3_NS).text)))
        if root.find("s3:IsTruncated", S3_NS).text != "true":
            return files
        token = root.find("s3:NextContinuationToken", S3_NS).text


def download(session, url: str, dest: Path, size: int) -> int:
    if dest.exists() and dest.stat().st_size == size:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(5):
        try:
            with session.get(url, timeout=60, stream=True) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        f.write(chunk)
            if tmp.stat().st_size != size:
                raise IOError(f"size mismatch for {url}")
            tmp.replace(dest)
            return size
        except (requests.RequestException, IOError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def main() -> None:
    cfg = load_config()
    mirror, prefix = cfg["data"]["mirror"], cfg["data"]["prefix"]
    raw_dir = cfg["paths"]["raw_dir"]
    rec_folder = f"records{cfg['data']['sampling_rate']}"
    session = make_session()

    print(f"Listing {mirror}/{prefix}/{rec_folder}/ ...")
    files = list_bucket(session, mirror, f"{prefix}/{rec_folder}/")
    for name in ["ptbxl_database.csv", "scp_statements.csv"]:
        r = session.head(f"{mirror}/{prefix}/{name}", timeout=60)
        r.raise_for_status()
        files.append((f"{prefix}/{name}", int(r.headers["Content-Length"])))
    total_mb = sum(s for _, s in files) / 1e6
    print(f"{len(files):,} files, {total_mb:,.0f} MB -> {raw_dir}")

    t0, got = time.time(), 0
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(download, session, f"{mirror}/{key}",
                            raw_dir / key[len(prefix) + 1:], size) for key, size in files]
        for job in tqdm(as_completed(jobs), total=len(jobs), unit="file"):
            got += job.result()
    print(f"Done: downloaded {got / 1e6:,.0f} MB in {time.time() - t0:,.0f} s "
          f"(the rest was already on disk).")


if __name__ == "__main__":
    main()
