FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY aegis ./aegis
COPY app ./app
COPY configs ./configs
COPY docs ./docs
COPY artifacts ./artifacts

RUN pip install --no-cache-dir .

EXPOSE 8501
CMD ["streamlit", "run", "app/main.py", "--server.address=0.0.0.0", "--server.port=8501"]

