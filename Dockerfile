FROM python:3.12-slim
COPY . /app
WORKDIR /app
RUN pip install --no-cache-dir .
CMD ["uvicorn", "core.main:app", "--host", "0.0.0.0", "--port", "8000"]
