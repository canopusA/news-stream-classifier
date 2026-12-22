FROM python:3.11-slim AS common
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app
RUN pip install --no-cache-dir "psycopg[binary]==3.2.9" confluent-kafka==2.12.2
COPY streaming /app/streaming
COPY producer/main.py /app/producer/main.py

FROM common AS writer
CMD ["python", "-m", "streaming.service", "writer"]

FROM common AS dashboard
RUN pip install --no-cache-dir streamlit==1.45.1 pandas==2.2.3 altair==5.5.0 numpy==1.26.4 pyarrow==19.0.1
CMD ["streamlit","run","streaming/ui.py","--server.address=0.0.0.0","--server.port=8501","--server.headless=true","--browser.gatherUsageStats=false","--server.fileWatcherType=none"]

FROM python:3.11-slim AS consumer
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONHASHSEED=42 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HOME=/data/hf-cache
COPY ml/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r /tmp/requirements.txt
RUN pip install --no-cache-dir "psycopg[binary]==3.2.9" confluent-kafka==2.12.2
ENV OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
COPY ml /app/ml
COPY streaming /app/streaming
CMD ["python","-m","streaming.service","consumer"]
