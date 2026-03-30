#!/usr/bin/env python3
"""
Script para processamento em lote de imagens
Uso: python processar_imagens.py
"""
import sys
from pathlib import Path

# Adicionar diretório pai ao path
sys.path.append(str(Path(__file__).parent.parent))

from app.model import CoffeeDetector

def main():
    # Configurações
    input_dir = "data/imagens_testes"
    output_dir = "data/Resultados_testes"
    
    print("Iniciando processamento em lote...")
    print(f"Input: {input_dir}")
    print(f"Output: {output_dir}")
    
    # Criar detector
    detector = CoffeeDetector()
    
    # Processar todas as imagens
    resultados = detector.process_batch(input_dir, output_dir)
    
    # Exibir resultados
    print("\n" + "="*50)
    print("RESULTADOS DO PROCESSAMENTO")
    print("="*50)
    
    for r in resultados:
        print(f"\nImagem: {r['imagem']}")
        print(f"  Frutos detectados: {r['total_frutos']}")
        print(f"  Resultado salvo: {r['arquivo_saida']}")
    
    print(f"\nTotal de imagens processadas: {len(resultados)}")
    print(f"Resultados salvos em: {output_dir}")

if __name__ == "__main__":
    main()