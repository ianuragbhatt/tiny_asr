"""List packages that the .venv installs although the NVIDIA image already has them.

Each one hides the image's build. Remove it from the resolve with a never-true override in pyproject.toml.

    ./container.sh uv run python checks/shadowed.py
"""

import importlib.metadata as md
import pathlib
import sys

ON_PURPOSE = {"nvidia-nvvm"}  # the driver refuses code from the image's newer compiler library

venv = pathlib.Path(sys.prefix).resolve()
mine, image = {}, {}
for dist in md.distributions():
    name = dist.metadata["Name"].lower().replace("_", "-")
    where = pathlib.Path(dist._path).resolve()
    (mine if venv in where.parents else image).setdefault(name, dist.version)
shadowed = sorted(set(mine) & set(image) - ON_PURPOSE)
for name in shadowed:
    print(f"{name:<25} venv {mine[name]:<16} image {image[name]}")
print(f"{len(shadowed)} shadowed")
