"""Atomic checkpoints with bounded retries for transient Windows file locks."""

import json
import os
import tempfile
import time
from pathlib import Path


def atomic_write_json(path, value, attempts=12):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".tmp",
                                         prefix=destination.name + ".", dir=destination.parent,
                                         delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(attempts):
            try:
                os.replace(temporary, destination)
                temporary = None
                return
            except PermissionError:
                if attempt == attempts - 1:
                    raise
                time.sleep(min(0.05 * 2 ** attempt, 1.0))
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except PermissionError:
                pass
