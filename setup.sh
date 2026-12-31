#!/bin/sh
# Fetch the TinyASR engine at a fixed commit, build it as a shared library, install the Python side.
set -eu
cd "$(dirname "$0")"
COMMIT=c2e03f26442ab2e4b9e14c3919a85eede2f86d84
if [ ! -d vendor/tinyasr ]; then
    git clone --filter=blob:none --sparse --no-checkout https://github.com/dkaraush/tinyasr.git vendor/tinyasr
    git -C vendor/tinyasr sparse-checkout set src include
fi
git -C vendor/tinyasr checkout --quiet "$COMMIT"
(cd vendor/tinyasr && cargo rustc --release --features c-api --crate-type cdylib)
uv sync
