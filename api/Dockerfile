FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY api/requirements_api.txt requirements_inference.txt /tmp/
# requirements_inference.txt points pip at the CPU-only PyTorch wheels
RUN pip install --no-cache-dir -r /tmp/requirements_inference.txt -r /tmp/requirements_api.txt

# seismic/ and api/ stay siblings, as in the repository
COPY seismic/ /app/seismic/
COPY api/ /app/api/

WORKDIR /app/api
ENV PYTHONPATH=/app:/app/api

EXPOSE 8080

# Migrations run when the container starts: at build time there is no database to migrate
CMD ["sh", "-c", "python manage.py migrate --noinput && exec gunicorn api_config.wsgi:application --bind 0.0.0.0:8080"]
