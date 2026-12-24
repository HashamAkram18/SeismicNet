"""Local development settings — SQLite, no Redis required."""

import os

from .base import *  # noqa: F403
from .base import BASE_DIR

DEBUG = True

ALLOWED_HOSTS = ["*"]

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "db.sqlite3",
    }
}

# Celery runs tasks synchronously in local dev — no Redis needed
CELERY_TASK_ALWAYS_EAGER = True
CELERY_TASK_EAGER_PROPAGATES = True

# Use local filesystem for artifacts
ARTIFACT_DIR = os.environ.get("SEISMIC_ARTIFACT_DIR", str(BASE_DIR.parent / "exported_models" / "seismic_v1"))
