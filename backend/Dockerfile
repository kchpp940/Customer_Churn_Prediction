FROM python:3.10-slim

WORKDIR /usr/src/app

# Copy requirements FIRST to leverage Docker cache
COPY api/requirements.txt ./api/requirements.txt

RUN pip install --upgrade pip
RUN pip install -r api/requirements.txt

# Copy API code and model file
COPY ./api ./api
COPY ./model.pkl ./model.pkl

# Explicitly set PYTHONPATH
ENV PYTHONPATH=/usr/src/app

# explicitly run command
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

