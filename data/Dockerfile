FROM python:3.10-slim

WORKDIR /app

RUN pip install --no-cache-dir pandas sqlalchemy psycopg2-binary

COPY . .

CMD ["python", "load_data.py"]
