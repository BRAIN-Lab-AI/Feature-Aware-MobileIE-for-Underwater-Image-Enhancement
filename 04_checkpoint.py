# checkpoint.py

import os
import tempfile
from pathlib import Path

import torch


class Checkpoint:
    def __init__(self, output_dir, resume_path=None):
        self.output_dir = Path(output_dir)
        self.resume_path = (
            Path(resume_path) if resume_path is not None else None
        )

    def save(self, filename, state):
        # Trainer supplies a filename such as "main_best.pt".
        if not filename or Path(filename).name != filename:
            raise ValueError("Provide a filename without directory components.")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        destination = self.output_dir / filename

        # Replace the checkpoint only after the new file is fully written.
        with tempfile.NamedTemporaryFile(
            dir=self.output_dir,
            prefix=f".{filename}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

        try:
            torch.save(state, temporary_path)
            os.replace(temporary_path, destination)
        finally:
            temporary_path.unlink(missing_ok=True)

    def load(self, device="cpu"):
        if self.resume_path is None:
            raise ValueError("No resume_path was supplied to Checkpoint.")

        if not self.resume_path.is_file():
            raise FileNotFoundError(
                f"Checkpoint file does not exist: {self.resume_path}"
            )

        return torch.load(
            self.resume_path,
            map_location=device,
            weights_only=True,
        )
