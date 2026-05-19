"""Centralised configuration for MinIO / S3 access.

All credentials and endpoints are read from environment variables so that no
secret is ever committed to the repository.  A local ``.env`` file (see
``.env.example``) is loaded automatically when ``python-dotenv`` is installed.

Required variables:

    MINIO_ENDPOINT      e.g. ``minio.example.org:9000``
    MINIO_ACCESS_KEY    user / access key
    MINIO_SECRET_KEY    secret key
    MINIO_BUCKET        bucket name

Optional:

    MINIO_SECURE        ``true`` to enable TLS (default: ``false``)
    MINIO_INPUT_PREFIX  prefix for input arrays   (default: ``vg-sas/input/``)
    MINIO_OUTPUT_PREFIX prefix for output objects (default: ``vg-sas/output/``)
"""

from __future__ import annotations

import os
from functools import lru_cache

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class ConfigError(RuntimeError):
    """Raised when a required configuration variable is missing."""


def _required(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ConfigError(
            f"Environment variable {name!r} is required but not set. "
            f"Copy .env.example to .env and fill in the credentials, "
            f"or export the variable in your shell."
        )
    return value


def _bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def endpoint() -> str:
    return _required("MINIO_ENDPOINT")


def access_key() -> str:
    return _required("MINIO_ACCESS_KEY")


def secret_key() -> str:
    return _required("MINIO_SECRET_KEY")


def bucket() -> str:
    return _required("MINIO_BUCKET")


def secure() -> bool:
    return _bool("MINIO_SECURE", default=False)


def input_prefix() -> str:
    return os.environ.get("MINIO_INPUT_PREFIX", "vg-sas/input/")


def output_prefix() -> str:
    return os.environ.get("MINIO_OUTPUT_PREFIX", "vg-sas/output/")


@lru_cache(maxsize=1)
def minio_client():
    """Return a cached :class:`minio.Minio` client built from env vars."""
    from minio import Minio
    return Minio(
        endpoint(),
        access_key=access_key(),
        secret_key=secret_key(),
        secure=secure(),
    )
