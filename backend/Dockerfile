FROM python:3.10-slim

WORKDIR /usr/src/app

COPY api/requirements.txt ./api/requirements.txt

RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r api/requirements.txt

COPY ./api ./api

ENV PYTHONPATH=/usr/src/app
ENV MODEL_PATH=/usr/src/app/model.pkl

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
