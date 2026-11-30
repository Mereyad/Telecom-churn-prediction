# Build from the project root:
#   docker build -f api/Dockerfile -t churn-api .
#   docker run -p 8000:8000 churn-api
FROM python:3.12-slim

# LightGBM needs OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

COPY src/ src/
COPY config/ config/
COPY models/churn_model.txt models/model_meta.json models/
COPY api/main.py api/main.py

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
