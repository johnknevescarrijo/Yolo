#%%
#apredendo comandos basicos
from ultralytics import YOLO
import os
from roboflow import Roboflow


model = YOLO('yolov8n.pt')



# %%

# ================= CONFIGURAÇÃO =================
API_KEY = "rUSxCcAoqp2DgIAd4EVX"  # Substitua pela sua
WORKSPACE = "johnk1004"   # Nome do workspace
PROJECT = "football-players-detection-3zvbc-pr4yl" #Nome do projeto 
# ================================================

print("🚀 Iniciando treinamento rápido com YOLOv8-Nano...")

# 1. Baixar dataset do Roboflow
print("📥 Baixando dataset do Roboflow...")
rf = Roboflow(api_key=API_KEY)
project = rf.workspace(WORKSPACE).project(PROJECT)
dataset = project.version(3).download("yolov8")

print(f"✅ Dataset baixado em: {dataset.location}")

# 2. Configurar treino rápido
model = YOLO('yolov8n.pt')  # NANO - o menor e mais rápido

print("\n🎯 Configuração do treino:")
print("   Modelo: YOLOv8 Nano")
print("   Épocas: 25 (rápido)")
print("   Batch: 8")
print("   Imagem: 320x320 (pequeno e rápido)")

# 3. Treinar (configuração mínima e rápida)
results = model.train(
    data=os.path.join(dataset.location, "data.yaml"),
    epochs=25,           # Poucas épocas para ser rápido
    imgsz=320,           # Imagens menores = mais rápido
    batch=8,             # Batch pequeno
    name='treino_nano_rapido',
    device='cpu',        # Use '0' se tiver GPU
    workers=2,           # Poucos workers
    verbose=True         # Mostra progresso
)

print("✅ Treinamento concluído!")
print(f"📁 Resultados salvos em: runs/detect/treino_nano_rapido/")
# %%
