#!/usr/bin/env bash
# Fetch the FlakeFlagger dataset (BSD 3-Clause) at a pinned commit.
set -euo pipefail
DEST="${1:-data/raw/FlakeFlagger}"
COMMIT=2fcbafc4713abbcc452bee07aa9681c7c8ccb707
if [ ! -d "$DEST/.git" ]; then
  git clone --quiet https://github.com/AlshammariA/FlakeFlagger.git "$DEST"
fi
git -C "$DEST" checkout --quiet "$COMMIT"
echo "FlakeFlagger at $COMMIT in $DEST"
