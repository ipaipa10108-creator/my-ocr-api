FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    OCR_INTRA_THREADS=1 \
    OCR_INTER_THREADS=1 \
    OCR_MAX_SIDE_LEN=1600 \
    OCR_DET_LIMIT_SIDE_LEN=1280 \
    OCR_REC_BATCH_NUM=2 \
    OCR_CLS_BATCH_NUM=2

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    pip uninstall -y opencv-python && \
    pip install --no-deps opencv-python-headless

COPY . .

EXPOSE 10000

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
