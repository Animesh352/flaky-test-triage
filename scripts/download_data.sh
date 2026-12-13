#!/usr/bin/env bash
# Fetch the FlakeFlagger dataset (BSD 3-Clause) at a pinned commit.
set -euo pipefail
DEST="${1:-data/raw/FlakeFlagger}"
COMMIT=2fcbafc4713abbcc452bee07aa9681c7c8ccb707
if [ ! -d "$DEST/.git" ]; then
  mkdir -p "$DEST"
  git -C "$DEST" init --quiet
  git -C "$DEST" remote add origin https://github.com/AlshammariA/FlakeFlagger.git
fi
git -C "$DEST" fetch --quiet --depth 1 origin "$COMMIT"
git -C "$DEST" checkout --quiet FETCH_HEAD
echo "FlakeFlagger at $COMMIT in $DEST"
