web: gunicorn project.wsgi --workers 1 --timeout 120
worker: celery -A project worker -l info --concurrency=2
