FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY cpp cpp
COPY recsys recsys
# -march=native is left out so the image runs on any x86-64 or arm64 host
RUN g++ -O3 -shared -fPIC -std=c++17 -o cpp/libhnsw.so cpp/hnsw.cpp
COPY artifacts/model.joblib artifacts/model.joblib
ENV MODEL_PATH=artifacts/model.joblib
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["uvicorn", "recsys.api:app", "--host", "0.0.0.0", "--port", "8000"]
