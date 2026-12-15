import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np


class EpisodeLogger:
    """In-memory episode logger with one atomic NPZ write at termination."""

    def __init__(self, output_path, metadata):
        self.output_path = Path(output_path)
        self.metadata = dict(metadata)
        self.buffers = defaultdict(list)

    def append(self, **values):
        for key, value in values.items():
            if isinstance(value, np.ndarray):
                self.buffers[key].append(value.copy())
            else:
                self.buffers[key].append(value)

    def write(self, termination_reason):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        metadata = dict(self.metadata)
        metadata["termination_reason"] = termination_reason
        metadata["completed_steps"] = len(self.buffers.get("step", []))

        arrays = {}
        for key, values in self.buffers.items():
            arrays[key] = np.asarray(values)
        arrays["metadata_json"] = np.asarray(json.dumps(metadata, sort_keys=True))

        temporary = tempfile.NamedTemporaryFile(
            dir=self.output_path.parent,
            prefix=f".{self.output_path.stem}.",
            suffix=".npz",
            delete=False,
        )
        temporary_path = Path(temporary.name)
        temporary.close()
        try:
            np.savez_compressed(temporary_path, **arrays)
            os.replace(temporary_path, self.output_path)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise
        return self.output_path
