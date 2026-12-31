#!/bin/sh
# Call the engine from Swift, without Python in the program. Python only unpacks the models here. Run ./setup.sh first.
set -eu
cd "$(dirname "$0")"
root=$(cd ../../.. && pwd)
mkdir -p build
(cd "$root/vendor/tinyasr" && cargo rustc --release --features c-api --crate-type staticlib --target-dir "$root/laptop/examples/swift/build/rust")
uv run --project "$root" python -c '
from pathlib import Path
from tiny_asr.models import fetch
for name in ("en-ru-uk.tzf", "hi-mr-ur.tzf", "ar.tzf", "silero_vad.onnx", "tinylid.bin"):
    Path("build", name).write_bytes(fetch(name))'
clip() {
    say -v "$1" -o "build/$2.aiff" "$3"
    ffmpeg -v error -y -i "build/$2.aiff" -ar 16000 -ac 1 -f f32le "build/$2.f32"
}
clip Tara en "Good morning everyone. The meeting is on Friday at three pm."
clip Lekha hi "मुझे कल की meeting का presentation तैयार करना है, please email भेज दो।"
clip Majed ar "صباح الخير، كيف حالك اليوم؟ أريد أن أشرب القهوة."
swiftc -O main.swift -I CTinyASR -L build/rust/release -o build/demo
cd build && ./demo
