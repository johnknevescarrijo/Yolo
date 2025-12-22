
# %%
# train_final.py - USA SEU extrair_frames.py
import os
import subprocess
import shutil
from ultralytics import YOLO
import cv2
import glob

print("=" * 60)
print("🚀 YOLO TRAIN - VERSÃO FINAL")
print("=" * 60)

def executar_extrair_frames():
    """Executa seu extrair_frames.py"""
    print("\n1️⃣ EXECUTANDO extrair_frames.py...")
    
    if not os.path.exists("extrair_frames.py"):
        print("❌ extrair_frames.py não encontrado!")
        return False
    
    try:
        # Executar seu script
        result = subprocess.run(["python", "extrair_frames.py"], 
                              capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ extrair_frames.py executado com sucesso!")
            return True
        else:
            print(f"❌ Erro ao executar: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"❌ Erro: {e}")
        return False

def criar_labels_realistas():
    """
    Cria labels REALISTAS (não vazios)
    Usa modelo COCO pré-treinado para gerar pseudo-labels
    """
    print("\n2️⃣ CRIANDO LABELS REALISTAS...")
    
    dataset_path = "datasets/my_person_dataset"
    
    if not os.path.exists(dataset_path):
        print("❌ Dataset não existe!")
        return False
    
    # Carregar modelo COCO para gerar labels
    print("   🤖 Carregando YOLOv8n para gerar labels...")
    try:
        model_coco = YOLO('yolov8n.pt')
    except:
        print("❌ Não foi possível carregar yolov8n.pt")
        return False
    
    # Processar imagens de treino
    train_img_dir = os.path.join(dataset_path, "train/images")
    train_label_dir = os.path.join(dataset_path, "train/labels")
    
    imagens = glob.glob(os.path.join(train_img_dir, "*.jpg"))
    
    if not imagens:
        print("❌ Nenhuma imagem encontrada!")
        return False
    
    print(f"   📸 Processando {len(imagens)} imagens...")
    
    labels_criados = 0
    pessoas_detectadas = 0
    
    for i, img_path in enumerate(imagens):
        # Carregar imagem
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        # Detectar pessoas com modelo COCO
        results = model_coco(img, conf=0.3, verbose=False)
        
        # Caminho do label
        img_name = os.path.basename(img_path)
        label_name = img_name.replace('.jpg', '.txt').replace('.jpeg', '.txt').replace('.png', '.txt')
        label_path = os.path.join(train_label_dir, label_name)
        
        # Criar arquivo de label
        with open(label_path, 'w') as f:
            if results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes.xywhn.cpu().numpy()
                classes = results[0].boxes.cls.cpu().numpy()
                confidences = results[0].boxes.conf.cpu().numpy()
                
                for box, cls, conf in zip(boxes, classes, confidences):
                    # Apenas pessoas (classe 0) com boa confiança
                    if int(cls) == 0 and conf > 0.4:
                        line = f"0 {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\n"
                        f.write(line)
                        pessoas_detectadas += 1
        
        if os.path.getsize(label_path) > 0:
            labels_criados += 1
        
        if (i + 1) % 20 == 0:
            print(f"   📊 {i+1}/{len(imagens)} imagens processadas")
    
    print(f"   ✅ Labels criados: {labels_criados}/{len(imagens)}")
    print(f"   👤 Pessoas detectadas: {pessoas_detectadas}")
    
    # Copiar alguns labels para validação também
    val_img_dir = os.path.join(dataset_path, "val/images")
    val_label_dir = os.path.join(dataset_path, "val/labels")
    
    if os.path.exists(val_img_dir):
        val_imagens = glob.glob(os.path.join(val_img_dir, "*.jpg"))
        
        for img_path in val_imagens:
            img = cv2.imread(img_path)
            if img is None:
                continue
            
            results = model_coco(img, conf=0.3, verbose=False)
            
            img_name = os.path.basename(img_path)
            label_name = img_name.replace('.jpg', '.txt')
            label_path = os.path.join(val_label_dir, label_name)
            
            with open(label_path, 'w') as f:
                if results[0].boxes is not None and len(results[0].boxes) > 0:
                    boxes = results[0].boxes.xywhn.cpu().numpy()
                    classes = results[0].boxes.cls.cpu().numpy()
                    confidences = results[0].boxes.conf.cpu().numpy()
                    
                    for box, cls, conf in zip(boxes, classes, confidences):
                        if int(cls) == 0 and conf > 0.4:
                            line = f"0 {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\n"
                            f.write(line)
    
    return True

def corrigir_data_yaml():
    """Corrige o data.yaml com caminho absoluto"""
    print("\n3️⃣ CORRIGINDO data.yaml...")
    
    dataset_path = "datasets/my_person_dataset"
    yaml_path = os.path.join(dataset_path, "data.yaml")
    
    if not os.path.exists(yaml_path):
        print("❌ data.yaml não existe!")
        return False
    
    # Obter caminho absoluto
    caminho_absoluto = os.path.abspath(dataset_path)
    
    # Ler conteúdo atual
    with open(yaml_path, 'r') as f:
        conteudo = f.read()
    
    # Substituir "path: ." por caminho absoluto
    if "path: ." in conteudo:
        conteudo = conteudo.replace("path: .", f"path: {caminho_absoluto}")
        print(f"   ✅ Caminho corrigido para: {caminho_absoluto}")
    elif "path:" not in conteudo:
        # Adicionar path se não existir
        linhas = conteudo.split('\n')
        linhas.insert(0, f"path: {caminho_absoluto}")
        conteudo = '\n'.join(linhas)
        print(f"   ✅ Caminho adicionado: {caminho_absoluto}")
    
    # Salvar corrigido
    with open(yaml_path, 'w') as f:
        f.write(conteudo)
    
    print(f"   📄 data.yaml corrigido")
    
    # Mostrar conteúdo
    print("\n   📋 Conteúdo final:")
    print("   " + "-" * 40)
    with open(yaml_path, 'r') as f:
        for linha in f.readlines()[:8]:
            print(f"   {linha.strip()}")
    print("   " + "-" * 40)
    
    return True

def treinar_modelo():
    """Treina o modelo YOLO"""
    print("\n4️⃣ TREINANDO MODELO...")
    
    dataset_path = "datasets/my_person_dataset"
    data_yaml = os.path.join(dataset_path, "data.yaml")
    
    if not os.path.exists(data_yaml):
        print(f"❌ {data_yaml} não existe!")
        return
    
    # Verificar se temos imagens e labels
    train_imgs = len(glob.glob(os.path.join(dataset_path, "train/images/*.jpg")))
    train_labels = len(glob.glob(os.path.join(dataset_path, "train/labels/*.txt")))
    
    print(f"   📊 Dataset: {train_imgs} imagens, {train_labels} labels")
    
    if train_imgs == 0:
        print("❌ Nenhuma imagem para treinar!")
        return
    
    if train_labels == 0:
        print("⚠️  Labels vazios! Usando pseudo-labels...")
        criar_labels_realistas()
    
    # Configurar para CPU
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    
    print("\n   🔄 Carregando modelo base...")
    try:
        model = YOLO('yolov8n.pt')
        print("   ✅ Modelo carregado")
    except Exception as e:
        print(f"   ❌ Erro: {e}")
        return
    
    print("\n   ⚙️  Configurações do treino:")
    print("      • Épocas: 50")
    print("      • Imagem: 640x640")
    print("      • Batch: 4")
    print("      • Augmentation: ATIVADO")
    
    print("\n   ⏳ Iniciando treinamento...")
    
    try:
        results = model.train(
            data=data_yaml,
            epochs=50,
            imgsz=640,
            batch=4,
            device='cpu',
            workers=0,
            patience=20,
            lr0=0.01,
            
            # Augmentation CRÍTICO
            augment=True,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=0.0,
            translate=0.1,
            scale=0.5,
            fliplr=0.5,
            
            name='person_trained',
            exist_ok=True,
            verbose=True,
            save=True,
            save_period=10
        )
        
        print("\n   ✅ TREINAMENTO CONCLUÍDO!")
        
        # Mostrar onde está o modelo
        model_dir = "runs/detect/person_trained"
        if os.path.exists(model_dir):
            print(f"   📁 Modelo salvo em: {model_dir}/weights/best.pt")
            
            # Listar arquivos
            print("\n   📋 Arquivos gerados:")
            for item in os.listdir(model_dir):
                if item.endswith(('.png', '.jpg', '.csv')):
                    print(f"      📄 {item}")
        
        # Testar rapidamente
        testar_modelo_rapido()
        
    except Exception as e:
        print(f"\n   ❌ ERRO NO TREINAMENTO: {e}")
        print("\n   💡 Tente:")
        print("      • Reduzir batch para 2: batch=2")
        print("      • Reduzir tamanho: imgsz=320")
        print("      • Verificar memória disponível")

def testar_modelo_rapido():
    """Testa o modelo recém-treinado"""
    print("\n5️⃣ TESTE RÁPIDO...")
    
    model_path = "runs/detect/person_trained/weights/best.pt"
    
    if not os.path.exists(model_path):
        print("   ❌ Modelo não encontrado!")
        return
    
    try:
        model = YOLO(model_path)
        print("   ✅ Modelo carregado para teste")
        
        # Testar com uma imagem do dataset
        test_img = None
        dataset_path = "datasets/my_person_dataset/train/images"
        
        if os.path.exists(dataset_path):
            imagens = glob.glob(os.path.join(dataset_path, "*.jpg"))
            if imagens:
                test_img = imagens[0]
                print(f"   📸 Testando com: {os.path.basename(test_img)}")
                
                results = model(test_img, conf=0.2, verbose=False)
                
                if results[0].boxes is not None and len(results[0].boxes) > 0:
                    num = len(results[0].boxes)
                    classes = results[0].boxes.cls.cpu().numpy()
                    pessoas = sum(1 for c in classes if int(c) == 0)
                    
                    print(f"   ✅ Detectou {num} objetos")
                    print(f"   👤 Pessoas: {pessoas}")
                    
                    if pessoas > 0:
                        print("   🎉 MODELO FUNCIONANDO!")
                    else:
                        print("   ⚠️  Detectou objetos mas não pessoas")
                else:
                    print("   ❌ Nada detectado")
        
        print("\n   🚀 Para testar com vídeos:")
        print("      python teste.py")
        
    except Exception as e:
        print(f"   ❌ Erro no teste: {e}")

def verificar_estado():
    """Verifica estado atual"""
    print("\n🔍 VERIFICANDO ESTADO ATUAL...")
    
    # Verificar vídeos
    videos = glob.glob("dataset/*.mp4")
    print(f"   📹 Vídeos em dataset/: {len(videos)}")
    
    if videos:
        print("   Primeiros 5 vídeos:")
        for v in videos[:5]:
            print(f"      • {os.path.basename(v)}")
    
    # Verificar dataset
    dataset_path = "datasets/my_person_dataset"
    if os.path.exists(dataset_path):
        train_imgs = len(glob.glob(os.path.join(dataset_path, "train/images/*.jpg")))
        train_labels = len(glob.glob(os.path.join(dataset_path, "train/labels/*.txt")))
        
        print(f"\n   📁 Dataset existente:")
        print(f"      Train: {train_imgs} imagens, {train_labels} labels")
        
        if train_labels == 0:
            print("      ⚠️  LABELS VAZIOS! Isso é o problema!")
    
    # Verificar treinamentos anteriores
    if os.path.exists("runs/detect"):
        treinos = os.listdir("runs/detect")
        print(f"\n   📊 Treinamentos anteriores: {len(treinos)}")
        for t in treinos[-3:]:  # Últimos 3
            print(f"      • {t}")

def main():
    """Função principal"""
    print("🎯 FLUXO COMPLETO DE TREINAMENTO")
    print("=" * 60)
    
    verificar_estado()
    
    print("\n" + "=" * 60)
    print("🤔 O QUE DESEJA FAZER?")
    print("=" * 60)
    print("1. Fluxo completo (RECOMENDADO)")
    print("   • Executa extrair_frames.py")
    print("   • Cria labels realistas")
    print("   • Corrige data.yaml")
    print("   • Treina modelo")
    print("\n2. Apenas treinar (dataset já existe)")
    print("\n3. Sair")
    
    opcao = input("\nEscolha (1/2/3): ").strip()
    
    if opcao == '1':
        print("\n" + "=" * 60)
        print("🚀 INICIANDO FLUXO COMPLETO")
        print("=" * 60)
        
        # 1. Limpar treinamentos antigos
        if os.path.exists("runs/detect"):
            shutil.rmtree("runs/detect")
            print("🗑️  Treinamentos antigos removidos")
        
        # 2. Executar seu extrair_frames.py
        if not executar_extrair_frames():
            print("❌ Falha na extração de frames")
            return
        
        # 3. Criar labels realistas
        if not criar_labels_realistas():
            print("⚠️  Usando labels existentes")
        
        # 4. Corrigir data.yaml
        if not corrigir_data_yaml():
            print("⚠️  Problema com data.yaml")
        
        # 5. Treinar
        treinar_modelo()
        
    elif opcao == '2':
        # Apenas treinar
        print("\n" + "=" * 60)
        print("🎯 TREINANDO COM DATASET EXISTENTE")
        print("=" * 60)
        
        # Verificar se dataset existe
        dataset_path = "datasets/my_person_dataset"
        if not os.path.exists(dataset_path):
            print("❌ Dataset não existe!")
            print("💡 Execute opção 1 primeiro")
            return
        
        # Verificar labels
        train_labels = len(glob.glob(os.path.join(dataset_path, "train/labels/*.txt")))
        if train_labels == 0:
            print("⚠️  Labels vazios! Criando labels realistas...")
            criar_labels_realistas()
        
        # Corrigir data.yaml
        corrigir_data_yaml()
        
        # Treinar
        treinar_modelo()
        
    else:
        print("👋 Saindo")

if __name__ == "__main__":
    main()
# %%
