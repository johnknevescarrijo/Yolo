#!/bin/bash
set -e

echo "🔍 Processando imagens de teste..."

# Executa o código Python diretamente dentro do container
docker exec coffee-detector-api python -c "
from app.model import CoffeeDetector
import sys

detector = CoffeeDetector()
resultados = detector.process_batch('data/imagens_testes', 'data/Resultados_testes')

print('\n' + '='*50)
print('RESULTADOS DO PROCESSAMENTO')
print('='*50)

for r in resultados:
    print(f\"\nImagem: {r['imagem']}\")
    print(f\"  Frutos detectados: {r['total_frutos']}\")
    print(f\"  Resultado salvo: {r['arquivo_saida']}\")

print(f\"\nTotal de imagens processadas: {len(resultados)}\")
print(f\"Resultados salvos em: data/Resultados_testes\")
"

echo "✅ Concluído! Resultados em data/Resultados_testes/"