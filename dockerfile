FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=1000 --retries 10 -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY . .

# Default command is for FastAPI; can be overridden in compose
CMD ["uvicorn", "backend.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
