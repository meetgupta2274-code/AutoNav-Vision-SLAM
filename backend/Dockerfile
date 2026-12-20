# AutoNav backend: FastAPI + SLAM + YOLO (CPU build).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    YOLO_AUTOINSTALL=false \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    AUTONAV_SERVER__HOST=0.0.0.0

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch first (much smaller than the default CUDA wheels), then the rest.
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir -r requirements.txt

COPY autonav ./autonav
COPY config ./config
COPY scripts ./scripts

# The YOLO weights are not in git; fetch the official yolo11n checkpoint at build time.
RUN mkdir -p models data \
    && cd models && python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')" \
    && useradd --create-home --uid 1000 autonav \
    && chown -R autonav:autonav /app

USER autonav
EXPOSE 8000
VOLUME ["/app/data"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/api/health', timeout=4).status == 200 else 1)"

CMD ["python", "-m", "autonav"]
