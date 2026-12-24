FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY cargas_atipicas ./cargas_atipicas

RUN useradd --create-home api
USER api

EXPOSE 8000
CMD ["uvicorn", "cargas_atipicas.api:app", "--host", "0.0.0.0", "--port", "8000"]
