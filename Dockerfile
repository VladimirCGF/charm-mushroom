# Imagem base leve com Python
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8501

WORKDIR /app

# Dependências Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Código-fonte e dados
COPY charm.py item_mapping.py train.py app.py ./
COPY data/ ./data/

# Treina (minera) o modelo durante o build -> gera artifacts/model.json
RUN python train.py --min-support 0.20 --min-confidence 0.90

EXPOSE 8501

# Healthcheck do Streamlit
HEALTHCHECK CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\",\"8501\")}/_stcore/health')" || exit 1

# $PORT permite rodar no Render (que define a porta por variável de ambiente)
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true"]
