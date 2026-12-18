# Packs the assistant and LaneSure's data into one container for Google Cloud Run or any container host.
FROM python:3.12-slim
# Tesseract reads scanned pages and images; poppler's pdftotext keeps the column layout of clause tables.
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr poppler-utils curl libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt
# Open-source model files are fetched at build time, never committed: Kokoro-82M voice, local Whisper, bge embeddings.
RUN mkdir -p app/models \
 && curl -sSL -o app/models/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx \
 && curl -sSL -o app/models/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin \
 && python -c "from faster_whisper import WhisperModel; WhisperModel('base.en', device='cpu', compute_type='int8')" \
 && python -c "from fastembed import TextEmbedding; list(TextEmbedding('BAAI/bge-small-en-v1.5').embed(['warm']))"
COPY . .
# Keys, SIU_PDF_PASSWORD and ADMIN_TOKEN are set as secrets or environment variables on the host, never here.
CMD ["python", "app/app.py"]
