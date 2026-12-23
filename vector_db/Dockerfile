FROM python:3.12-slim
RUN pip install --no-cache-dir "fastembed==0.7.*" "psycopg[binary]==3.2.*" "pandas==2.*" "numpy==2.*"
WORKDIR /data
ENTRYPOINT ["python", "-u", "/data/vector_db/vdb.py"]
