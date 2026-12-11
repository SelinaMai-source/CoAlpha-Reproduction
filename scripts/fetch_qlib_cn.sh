#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
mkdir -p .local/downloads
archive='.local/downloads/qlib-cn-2026-12-06.tar.gz'
stage="$archive.partial"
url='https://github.com/chenditc/investment_data/releases/download/2026-12-06/qlib_bin.tar.gz'
expected='75115a4cef2ed0db809e438419aa9086123912678f5ea4548c7a7ec1dfcae05a'
bytes=574255456
if [[ ! -f "$archive" ]]; then
    size=0
    if [[ -f "$stage" ]]; then size=$(stat -c %s "$stage"); fi
    if (( size < bytes )); then
        curl --fail --location --retry 2 --max-time 1800 --continue-at - --output "$stage" "$url"
    fi
    printf '%s  %s\n' "$expected" "$stage" | sha256sum -c -
    mv -- "$stage" "$archive"
fi
printf '%s  %s\n' "$expected" "$archive" | sha256sum -c -
.local/qlib-env/bin/python - "$archive" <<'PY'
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

dest = Path(".local/data/providers/qlib-cn-2026-12-06").absolute()
dest.parent.mkdir(parents=True, exist_ok=True)
if not dest.exists():
    with TemporaryDirectory(dir=dest.parent) as tmp:
        with tarfile.open(sys.argv[1]) as archive:
            archive.extractall(tmp, filter="data")
        matches = list(Path(tmp).rglob("calendars/day.txt"))
        if len(matches) != 1:
            raise RuntimeError("Could not identify the extracted Qlib provider")
        provider = matches[0].parents[1]
        provider.rename(dest)
print(dest)
PY
