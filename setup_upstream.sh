#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

checkout() {
  local dir="$1" url="$2" revision="$3"
  if [[ ! -e "$dir" ]]; then
    git clone -- "$url" "$dir"
    git -C "$dir" checkout --detach "$revision"
  fi
  if [[ "$(git -C "$dir" rev-parse --show-toplevel)" != "$PWD/$dir" ||
        "$(git -C "$dir" rev-parse HEAD)" != "$revision" ]]; then
    echo "Expected $dir at $revision. Use a fresh checkout for this setup." >&2
    exit 1
  fi
}

checkout MotionFix https://github.com/atnikos/motionfix.git e6b437e6a17f26b2066f9c142600146f035da6bf
checkout EchoMotion https://github.com/D2I-ai/EchoMotion.git fed3a53de8d814418c7293ccba114ed4a8804c02
patch="$PWD/patches/echomotion.patch"
if ! git -C EchoMotion apply --unidiff-zero --reverse --check "$patch" 2>/dev/null; then
  git -C EchoMotion apply --unidiff-zero --check "$patch"
  git -C EchoMotion apply --unidiff-zero "$patch"
fi
