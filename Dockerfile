FROM python:3.12-slim
ARG INSTALL_ML=0
WORKDIR /app
RUN apt-get update && \
    apt-get install -y --no-install-recommends fonts-dejavu-core && \
    if [ "$INSTALL_ML" = "1" ]; then \
      apt-get install -y --no-install-recommends libgl1 libglib2.0-0; \
    fi && \
    rm -rf /var/lib/apt/lists/*
COPY requirements.core.lock.txt requirements.lock.txt ./
RUN pip install --no-cache-dir -r requirements.core.lock.txt && \
    if [ "$INSTALL_ML" = "1" ]; then \
      pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        sentence-transformers==6.3.0 docling==2.156.0 docling-core==2.109.0 rapidocr-onnxruntime==1.2.3; \
    fi && \
    useradd -m docflow
COPY pyproject.toml alembic.ini ./
COPY migrations ./migrations
COPY src ./src
COPY fixtures ./fixtures
ENV PYTHONPATH=/app/src:/app
RUN mkdir -p /var/lib/docflow/artifacts && chown -R docflow:docflow /var/lib/docflow /app
USER docflow
CMD ["uvicorn", "docflow.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
