FROM python:3.13.9-slim

LABEL org.opencontainers.image.source="https://github.com/Erfan-Afshinnia/solar-power-ml-pipeline"

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY models/ ./models/

# The commit this image was built from, shown by GET /version
ARG GIT_SHA=unknown
ENV GIT_SHA=${GIT_SHA} \
    PYTHONUNBUFFERED=1

EXPOSE 8000

# Render sets PORT (10000 by default); locally and in CI the API uses 8000
CMD ["sh", "-c", "exec uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
