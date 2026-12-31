"""Make a tiny data set from FLEURS Hindi validation clips, to check that training runs. It is too small to learn from.

python3 smoke_data.py       writes work/smoke/{a,b,dev}.jsonl
"""

import io
import json
import os
import subprocess
import tarfile
from pathlib import Path

SOURCE = "https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/hi_in"
FOLDER = Path(os.environ.get("WORK", Path(__file__).parent / "work")) / "smoke"

(FOLDER / "wav").mkdir(parents=True, exist_ok=True)
download = ["curl", "-sfL"]
table = subprocess.run([*download, f"{SOURCE}/dev.tsv"], check=True, capture_output=True, text=True).stdout
text = {row[1]: row[2] for row in (line.split("\t") for line in table.splitlines())}
archive = subprocess.run([*download, f"{SOURCE}/audio/dev.tar.gz"], check=True, capture_output=True).stdout
rows = []
with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
    for member in tar:
        name = Path(member.name).name
        if member.isfile() and name in text:
            (FOLDER / "wav" / name).write_bytes(tar.extractfile(member).read())
            rows.append({"id": Path(name).stem, "audio": f"wav/{name}", "text": text[name].replace("।", ".").strip()})
for part, chosen in (("dev", rows[:40]), ("a", rows[40::2]), ("b", rows[41::2])):
    (FOLDER / f"{part}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in chosen))
    print(part, len(chosen), "clips")
(FOLDER / "mix.json").write_text(json.dumps({str(FOLDER / f"{part}.jsonl.gz"): 0.5 for part in "ab"}))
