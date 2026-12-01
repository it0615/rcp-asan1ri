"""Resolve a sealed archive's original checkout paths in a relocated release."""
import os
from pathlib import Path, PurePosixPath


def archive_path(value):
    origin = os.environ.get('ASAN_ARCHIVE_ORIGIN')
    original = PurePosixPath(value)
    if origin and original.is_relative_to(origin):
        relative = original.relative_to(origin)
        if '..' in relative.parts:
            raise ValueError('Invalid archive location')
        return Path(__file__).resolve().parents[2].joinpath(*relative.parts)
    return Path(value)
