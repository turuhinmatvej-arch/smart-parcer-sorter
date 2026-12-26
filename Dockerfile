from python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "import nltk; nltk.download("punkt_tab"); nltk.download ("stopwords"): nltk.download ("wol")"

COPY src/ ./src/

RUN mkdir -p input output

CMD ["python", "src/main.py"]