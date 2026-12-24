"""Django project package.

Importing the Celery app here lets @shared_task find the configured broker from the web process.
"""

from api_config.celery import app as celery_app

__all__ = ["celery_app"]
