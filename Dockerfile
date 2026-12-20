FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src ./src
COPY config ./config
RUN pip install --no-cache-dir --no-deps .

# Session 6, Stage 15: the image holds code only. The model comes from the registry when the API starts.
# The code's version comes from pyproject.toml through `make build`; /ready reports it.
ARG APP_VERSION=dev
ENV APP_VERSION=${APP_VERSION}

EXPOSE 8888
CMD ["uvicorn", "ids.api:app", "--host", "0.0.0.0", "--port", "8888"]
