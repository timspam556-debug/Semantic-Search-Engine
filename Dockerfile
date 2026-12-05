FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY search_engine/ search_engine/
COPY data/demo_corpus.jsonl data/demo_corpus.jsonl
RUN useradd --system search
USER search
ENV HOST=0.0.0.0 PORT=8080 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
EXPOSE 8080
CMD ["python","-m","search_engine.api"]
