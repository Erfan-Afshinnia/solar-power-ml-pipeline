FROM python:3.13.9-slim

LABEL org.opencontainers.image.source="https://github.com/Erfan-Afshinnia/solar-power-ml-pipeline"

# Lets AWS Lambda talk to a normal web server. Outside Lambda it does nothing.
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:1.1.0 /lambda-adapter /opt/extensions/lambda-adapter
ENV PORT=8000 AWS_LWA_ASYNC_INIT=true

WORKDIR /app

COPY requirements-api.txt .

RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ ./src/
COPY models/ ./models/

# The commit this image was built from, shown by GET /version
ARG GIT_SHA=unknown
ENV GIT_SHA=${GIT_SHA} \
    PYTHONUNBUFFERED=1

EXPOSE 8000

# Render sets PORT (10000 by default); locally and in CI the API uses 8000
CMD ["sh", "-c", "exec uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
