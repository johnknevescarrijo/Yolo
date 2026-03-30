
FROM ultralytics/ultralytics:latest

WORKDIR /app

# Instalar dependências
RUN pip install --no-cache-dir fastapi uvicorn[standard] python-multipart

# Copiar toda a estrutura
COPY . .

# Criar diretórios necessários
RUN mkdir -p data/imagens_testes data/Resultados_testes /tmp/uploads
RUN chmod 777 /tmp/uploads

# Definir PYTHONPATH
ENV PYTHONPATH=/app

EXPOSE 8000

# Comando apontando para app.main
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
