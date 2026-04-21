
#%%
# test_video_simple_fixed.py
from ultralytics import YOLO
import os
import glob

print("=" * 50)
print("🎬 TESTE SIMPLES DE DETECÇÃO")
print("=" * 50)

# 1. ENCONTRAR MODELO
print("\n🔍 Buscando modelo...")

# Procurar best.pt
model_path = None
if os.path.exists("runs/detect"):
    # Listar todas as pastas de treino
    for folder in os.listdir("runs/detect"):
        weights_path = f"runs/detect/{folder}/weights/best.pt"
        if os.path.exists(weights_path):
            model_path = weights_path
            print(f"✅ Encontrado: {model_path}")
            break

if not model_path:
    print("❌ best.pt não encontrado!")
    print("💡 Execute: python train.py")
    exit()

# 2. CARREGAR MODELO
print("🔄 Carregando modelo...")
try:
    model = YOLO(model_path)
    print("✅ Modelo carregado!")
except Exception as e:
    print(f"❌ Erro: {e}")
    exit()

# 3. VERIFICAR PASTA DE VÍDEOS
video_dir = "videos"
if not os.path.exists(video_dir):
    print(f"⚠️  Criando pasta '{video_dir}'...")
    os.makedirs(video_dir)
    print(f"💡 Coloque vídeos em '{video_dir}/'")
    exit()

# 4. LISTAR VÍDEOS
videos = []
for ext in ['.mp4', '.avi', '.mov', '.mkv']:
    videos.extend(glob.glob(f"{video_dir}/*{ext}"))

if not videos:
    print(f"❌ Nenhum vídeo em '{video_dir}/'")
    exit()

print(f"\n🎬 {len(videos)} vídeo(s) encontrado(s):")
for v in videos:
    print(f"   • {os.path.basename(v)}")

# 5. PROCESSAR VÍDEOS
print("\n" + "=" * 50)
print("🔥 PROCESSANDO VÍDEOS")
print("=" * 50)

for i, video_path in enumerate(videos):
    print(f"\n📹 [{i+1}/{len(videos)}] {os.path.basename(video_path)}")
    
    # Testar com confiança baixa
    try:
        # Método com stream para evitar problemas de memória
        results = model.predict(
            source=video_path,
            conf=0.1,      # Confiança BAIXA
            device='cpu',
            stream=True,   # Processa em streaming
            save=True,
            save_txt=False,
            verbose=False,
            project="video_results",
            name=f"video_{i+1}",
            exist_ok=True
        )
        
        # Contar detecções
        total_detections = 0
        for result in results:
            if result.boxes is not None:
                total_detections += len(result.boxes)
        
        print(f"   ✅ Concluído!")
        print(f"   📊 Detecções totais: {total_detections}")
        
        if total_detections == 0:
            print(f"   ⚠️  Nenhuma detecção!")
            print(f"   💡 Tente conf=0.05")
        
    except Exception as e:
        print(f"   ❌ Erro: {e}")

print("\n" + "=" * 50)
print("🎉 FIM DO PROCESSAMENTO")
print("=" * 50)

print("\n📁 Resultados em: video_results/")
print("\n💡 Se não detectou nada:")
print("1. Treine novamente: python train.py")
print("2. Use conf=0.05 no teste")
print("3. Verifique se os vídeos têm pessoas visíveis")
# %%
