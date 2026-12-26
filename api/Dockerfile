FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf \
    MODELS_DIR=/models

# espeak-ng is used by Kokoro for phonemization; ffmpeg libs come with PyAV wheels
RUN apt-get update && apt-get install -y --no-install-recommends espeak-ng curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake ungated model weights into the image so the first request does not stall.
# Only config.py is copied here so code edits don't invalidate this large layer.
COPY app/__init__.py app/config.py ./app/
COPY download_models.py .
RUN python download_models.py

COPY . .
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
