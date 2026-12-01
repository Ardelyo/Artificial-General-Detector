FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Unprivileged system user that owns the application directory.
RUN groupadd --system agd \
    && useradd --system --gid agd --home-dir /app --no-create-home --shell /usr/sbin/nologin agd

WORKDIR /app
COPY --chown=agd:agd . /app
RUN pip install --no-cache-dir . && chown -R agd:agd /app

USER agd
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; r = urllib.request.urlopen('http://127.0.0.1:8000/v1/health', timeout=4); sys.exit(0 if r.status == 200 else 1)"]

CMD ["uvicorn", "core.main:app", "--host", "0.0.0.0", "--port", "8000"]
