FROM node:22-bookworm-slim AS frontend

WORKDIR /app
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn

COPY app.py .
COPY models ./models
COPY --from=frontend /app/dist ./dist

ENV PORT=10000
ENV TF_CPP_MIN_LOG_LEVEL=2
ENV OMP_NUM_THREADS=1

EXPOSE 10000

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 2 --timeout 180 app:app"]