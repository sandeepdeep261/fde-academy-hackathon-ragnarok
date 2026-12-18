# Packs the assistant and LaneSure's data into one container for Google Cloud Run or any container host.
FROM python:3.12-slim
# Tesseract reads scanned pages and images; poppler's pdftotext keeps the column layout of clause tables.
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr poppler-utils curl libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir --default-timeout=120 --retries 5 -r app/requirements.txt
# OpenCV (pulled in by RapidOCR, which runs PaddleOCR's models) needs these system libraries to import
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
# fastembed (embeddings, reranker) and Hugging Face downloads land in the image, so a cold start fetches nothing
ENV FASTEMBED_CACHE_PATH=/srv/.model_cache HF_HOME=/srv/.model_cache/hf
# Open-source model files are fetched at build time, never committed: Kokoro-82M voice, local Whisper, bge embeddings.
RUN mkdir -p app/models \
 && curl -sSL -o app/models/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx \
 && curl -sSL -o app/models/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin \
 && python -c "from faster_whisper import WhisperModel; WhisperModel('small.en', device='cpu', compute_type='int8')" \
 && python -c "from fastembed import TextEmbedding; list(TextEmbedding('BAAI/bge-small-en-v1.5').embed(['warm']))" \
 && python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder; list(TextCrossEncoder('BAAI/bge-reranker-base').rerank('warm', ['up']))"
# The embedding model, the reranker (1 GB) and Kokoro need about 2 GB of memory together: deploy with --memory 4Gi.
COPY . .
# Keys, SIU_PDF_PASSWORD and ADMIN_TOKEN are set as secrets or environment variables on the host, never here.
CMD ["python", "app/app.py"]
