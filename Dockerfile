# Packs the assistant and LaneSure's data into one container for Google Cloud Run or any container host.
FROM python:3.12-slim
# Tesseract reads scanned pages and images; poppler's pdftotext keeps the column layout of clause tables.
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr poppler-utils && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt
COPY . .
# Keys, LLM_CHAIN and SIU_PDF_PASSWORD are set as secrets or environment variables on the host, never here.
ENV EMBEDDINGS=0
CMD ["python", "app/app.py"]
