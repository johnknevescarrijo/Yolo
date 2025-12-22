
#%%
# extract_frames.py - VERSÃO MULTI-VÍDEO
#%%
import cv2
import os
from pathlib import Path

# CORREÇÃO: Agora vai processar TODOS os vídeos da pasta dataset
dataset_dir = "dataset"
output_dir = "datasets/my_person_dataset"

print("=" * 50)
print("🔍 VERIFICANDO VÍDEOS NA PASTA DATASET")
print("=" * 50)

# Listar todos os vídeos
video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.MP4']
video_files = []

if os.path.exists(dataset_dir):
    for file in os.listdir(dataset_dir):
        if any(file.lower().endswith(ext) for ext in video_extensions):
            video_files.append(os.path.join(dataset_dir, file))
            print(f"✅ Vídeo encontrado: {file}")

print(f"\n🎬 Total de vídeos encontrados: {len(video_files)}")

if len(video_files) == 0:
    print("❌ Nenhum vídeo encontrado na pasta 'dataset/'!")
    print("   Formatos aceitos: .mp4, .avi, .mov, .mkv")
    exit(1)

# 1. Criar estrutura de pastas
print("\n📁 Criando estrutura de pastas...")
folders = [
    f"{output_dir}/train/images",
    f"{output_dir}/val/images", 
    f"{output_dir}/train/labels",
    f"{output_dir}/val/labels"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)
    print(f"   ✅ {folder}")

total_frames_saved = 0
frame_counter = 0  # Contador global de frames

# Processar cada vídeo
for video_idx, video_path in enumerate(video_files):
    print(f"\n{'='*40}")
    print(f"🎬 Processando vídeo {video_idx+1}/{len(video_files)}")
    print(f"📹 Arquivo: {os.path.basename(video_path)}")
    print(f"{'='*40}")
    
    if not os.path.exists(video_path):
        print(f"❌ Arquivo não existe: {video_path}")
        continue
    
    # Abrir vídeo
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"❌ Não foi possível abrir o vídeo!")
        print("   Verifique se tem codecs instalados:")
        print("   sudo apt-get install ffmpeg libsm6 libxext6")
        continue
    
    # Obter informações do vídeo
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"📊 Informações:")
    print(f"   • Resolução: {width}x{height}")
    print(f"   • FPS: {fps:.1f}")
    print(f"   • Total de frames: {total_frames}")
    print(f"   • Duração: {duration:.1f} segundos")
    
    # Extrair frames (1 a cada 10 frames para evitar muitas imagens similares)
    print(f"⏳ Extraindo frames (1 a cada 10)...")
    video_frames_saved = 0
    count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # Extrair 1 frame a cada 10
        if count % 10 == 0:
            # Distribuir entre train (80%) e val (20%)
            # Use o contador GLOBAL para garantir distribuição consistente
            folder = "train" if frame_counter % 5 < 4 else "val"
            
            # Nome do arquivo inclui o vídeo de origem
            video_name = os.path.splitext(os.path.basename(video_path))[0]
            img_name = f"{video_name}_frame_{frame_counter:06d}.jpg"
            img_path = os.path.join(output_dir, folder, "images", img_name)
            
            # Salvar imagem
            success = cv2.imwrite(img_path, frame)
            
            if success:
                # Criar arquivo de label vazio (você vai anotar depois)
                label_name = f"{video_name}_frame_{frame_counter:06d}.txt"
                label_path = os.path.join(output_dir, folder, "labels", label_name)
                
                with open(label_path, 'w') as f:
                    # Labels vazios por enquanto
                    pass
                
                video_frames_saved += 1
                total_frames_saved += 1
                frame_counter += 1
                
                # Mostrar progresso
                if video_frames_saved % 5 == 0:
                    progress = (count / total_frames) * 100
                    print(f"   ✅ {video_frames_saved} frames deste vídeo salvos ({progress:.1f}%)")
        
        count += 1
    
    cap.release()
    print(f"🎉 Vídeo processado: {video_frames_saved} frames extraídos")
    print(f"📈 Total acumulado: {total_frames_saved} frames")

print(f"\n{'='*50}")
print("🎉 EXTRAÇÃO DE TODOS OS VÍDEOS CONCLUÍDA!")
print(f"{'='*50}")
print(f"   • Total de vídeos processados: {len(video_files)}")
print(f"   • Total de frames salvos: {total_frames_saved}")
print(f"   • Taxa: 1 frame a cada 10 frames")

# 5. Criar data.yaml
print(f"\n📄 Criando data.yaml...")
yaml_content = f"""# Dataset gerado a partir de {len(video_files)} vídeos
path: .  # IMPORTANTE: usar ponto
train: train/images
val: val/images
test:

# Classes
nc: 1
names: ['person']

# Informações
source_videos: {len(video_files)}
total_frames: {total_frames_saved}
extraction_rate: 1 every 10 frames
"""

yaml_path = os.path.join(output_dir, "data.yaml")
with open(yaml_path, 'w') as f:
    f.write(yaml_content)

print(f"✅ data.yaml criado em: {yaml_path}")

# 6. Verificar resultado
print(f"\n🔍 VERIFICANDO RESULTADO:")
train_images = os.listdir(f"{output_dir}/train/images")
val_images = os.listdir(f"{output_dir}/val/images")

print(f"   📁 train/images: {len(train_images)} imagens")
print(f"   📁 val/images: {len(val_images)} imagens")

if train_images:
    sample = os.path.join(output_dir, "train/images", train_images[0])
    img = cv2.imread(sample)
    if img is not None:
        print(f"   📸 Exemplo: {train_images[0]} - {img.shape[1]}x{img.shape[0]}")

print(f"\n🚀 PRÓXIMO PASSO:")
print(f"1. Execute o train.py normalmente")
print(f"2. Ou: yolo train data={output_dir}/data.yaml model=yolov8n.pt epochs=50")
print(f"3. Depois teste com: python teste.py")
# %%
# %%
