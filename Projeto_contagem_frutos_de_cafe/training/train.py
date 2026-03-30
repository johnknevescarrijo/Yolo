# -*- coding: utf-8 -*-
"""
Treinamento Original do Modelo de Detecção de Frutos de Café
Baseado no notebook Colab: 
https://colab.research.google.com/drive/1xFijRgNFQGniuurfuuXSmlF5n4JobR01

Este script contém exatamente os mesmos parâmetros e configurações usados no treinamento original.
"""

import os
import sys
from pathlib import Path

# Instalar dependências (comentado pois no Docker já está instalado)
# !pip install --upgrade pip
# !pip install -q ultralytics roboflow opencv-python matplotlib pyyaml tqdm scipy

from roboflow import Roboflow
from ultralytics import YOLO
import cv2

def train_original_model():
    """
    Treinamento original com os parâmetros do Colab
    """
    print("="*60)
    print("TREINAMENTO ORIGINAL - DETECÇÃO DE FRUTOS DE CAFÉ")
    print("="*60)
    
    # 1. Configurar Roboflow e baixar dataset
    print("\n📥 Baixando dataset do Roboflow...")
    rf = Roboflow(api_key="rUSxCcAoqp2DgIAd4EVX")
    project = rf.workspace("johnk1004").project("deteccao_de_frutos_de_cafe")
    version = project.version(2)
    dataset = version.download("yolov8")
    
    print(f"✅ Dataset baixado em: {dataset.location}")
    
    # 2. Carregar modelo small (yolov8s-seg.pt)
    print("\n🤖 Carregando modelo base: yolov8s-seg.pt")
    model = YOLO('yolov8s-seg.pt')
    
    # 3. Configurações de treinamento (exatamente como no Colab)
    print("\n🚀 Iniciando treinamento...")
    print("   Parâmetros:")
    print("   - Epochs: 100")
    print("   - Image size: 1024")
    print("   - Batch size: 8")
    print("   - Mosaic: 1.0")
    print("   - Mixup: 0.1")
    print("   - Rotation: 15°")
    print("   - HSV augmentations: H=0.015, S=0.7")
    
    results = model.train(
        data='Detecção_de_frutos_de_cafe-2/data.yaml',
        epochs=100,
        imgsz=1024,          # Aumentamos para 1024 para capturar frutos distantes
        batch=8,             # Reduzi o batch pois 1024 consome muita memória da GPU
        plots=True,
        device=0,
        # Hiperparâmetros de Data Augmentation (Aumento de Dados)
        mosaic=1.0,          # Mistura 4 imagens em uma (ótimo para escala pequena)
        mixup=0.1,           # Cria sobreposições para lidar com frutos escondidos
        hsv_h=0.015,         # Pequenas variações de cor
        hsv_s=0.7,           # Aumenta saturação (ajuda a diferenciar verde do fruto do verde da folha)
        degrees=15.0         # Rotaciona imagens para o modelo aprender vários ângulos
    )
    
    print("\n✅ Treinamento concluído!")
    
    # 4. Caminho do modelo treinado
    model_path = '/content/runs/segment/train/weights/best.pt'
    print(f"\n📁 Modelo salvo em: {model_path}")
    
    # 5. Exibir métricas finais
    print("\n📊 Métricas do modelo:")
    if hasattr(results, 'results'):
        print(f"   - mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")
        print(f"   - mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
    
    return model_path

def download_trained_model():
    """
    Função para baixar o modelo treinado (equivalente ao files.download do Colab)
    """
    from google.colab import files
    print("\n📥 Baixando modelo treinado...")
    files.download('/content/runs/segment/train/weights/best.pt')
    print("✅ Download concluído!")

if __name__ == "__main__":
    # Treinar modelo
    model_path = train_original_model()
    
    # Opcional: baixar modelo (descomente se estiver no Colab)
    # download_trained_model()