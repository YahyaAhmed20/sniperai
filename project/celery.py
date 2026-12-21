"""
Celery application configuration for project.

Reads broker and result backend URLs from environment variables
(``CELERY_BROKER_URL`` and ``CELERY_RESULT_BACKEND``), defaulting to Redis
on localhost:6379. Task execution is eager by default in development unless
``CELERY_TASK_ALWAYS_EAGER`` is explicitly overridden.
"""

import os

from celery import Celery

# Set the default Django settings module for the 'celery' program.
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "project.settings")

app = Celery("project")

# Using a string here means the worker doesn't have to serialize
# the configuration object to child workers.
app.config_from_object("django.conf:settings", namespace="CELERY")

# Load task modules from all registered Django apps.
app.autodiscover_tasks()


@app.task(bind=True, ignore_result=True)
def debug_task(self):
    print(f"Request: {self.request!r}")
