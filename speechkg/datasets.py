# Purpose: Downloads the PriMock57 consultation dataset (transcripts, notes, audio) over HTTPS.

from __future__ import annotations

from pathlib import Path

import requests

from .kb import DATA_DIR

REPO = "babylonhealth/primock57"
API = f"https://api.github.com/repos/{REPO}"
UA = {"User-Agent": "SpeechKG-research-prototype/0.1", "Accept": "application/vnd.github+json"}
PRIMOCK_DIR = DATA_DIR / "primock57"


# Default branch of the PriMock57 repository.
def _branch() -> str:
    return requests.get(API, headers=UA, timeout=30).json().get("default_branch", "main")


# List the files in one folder of the repository.
def _list(folder: str, branch: str) -> list[dict]:
    r = requests.get(f"{API}/contents/{folder}", params={"ref": branch}, headers=UA, timeout=60)
    r.raise_for_status()
    return [f for f in r.json() if f["type"] == "file"]


# Stream a URL to a local file.
def _save(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, headers={"User-Agent": UA["User-Agent"]}, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)


# Download PriMock57 transcripts, notes, licence and requested audio over HTTPS (no git).
def fetch_primock(dest: Path = PRIMOCK_DIR, audio_cases: list[str] | None = None, log=print) -> Path:
    branch = _branch()
    for name in ("LICENSE.md", "README.md"):
        if not (dest / name).exists():
            _save(f"https://raw.githubusercontent.com/{REPO}/{branch}/{name}", dest / name)
    for folder in ("transcripts", "notes"):
        files = _list(folder, branch)
        todo = [f for f in files if not (dest / folder / f["name"]).exists()]
        log(f"{folder}: {len(files)} files, {len(todo)} to download")
        for f in todo:
            _save(f["download_url"], dest / folder / f["name"])
    for case in audio_cases or []:
        for role in ("doctor", "patient"):
            name = f"{case}_{role}.wav"
            path = dest / "audio" / name
            if path.exists() and path.stat().st_size > 10_000:
                continue
            log(f"audio: {name}")
            _save(f"https://media.githubusercontent.com/media/{REPO}/{branch}/audio/{name}", path)
    return dest
