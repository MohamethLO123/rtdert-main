# Build depuis le dossier RT-DERT/ :
#   docker build -f server/.Dockerfile -t platevision-rtdetr .
#   docker run -p 5001:5001 platevision-rtdetr

FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libsm6 libxrender1 libxext6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY server/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server/app.py .
COPY model/best.pt ./model/best.pt
COPY client/ ./client/

EXPOSE 5001
CMD ["python", "app.py"]