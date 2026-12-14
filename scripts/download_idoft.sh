#!/usr/bin/env bash
# Fetch the IDoFT flaky test list at a pinned commit.
# Cite: International Dataset of Flaky Tests (IDoFT), https://mir.cs.illinois.edu/flakytests
set -euo pipefail
DEST="${1:-data/raw/idoft}"
COMMIT=4903dc9233eead4e4191c66f9ed0b14eea091052
if [ ! -d "$DEST/.git" ]; then
  rm -rf "$DEST"; mkdir -p "$DEST"
  git -C "$DEST" init --quiet
  git -C "$DEST" remote add origin https://github.com/TestingResearchIllinois/idoft.git
fi
git -C "$DEST" fetch --quiet --depth 1 origin "$COMMIT"
git -C "$DEST" checkout --quiet FETCH_HEAD
