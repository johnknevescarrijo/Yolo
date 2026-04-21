import cv2
from ultralytics import YOLO
import numpy as np
import os
from pathlib import Path

# Criar pasta de resultados se não existir
os.makedirs('Resultados_testes', exist_ok=True)

# Carregar modelo
model = YOLO('best.pt')

# Configurações
slice_size = 320       
overlap = 160          
conf_threshold = 0.02  
imgsz_inference = 1024 

# Definir caminho da pasta de imagens de teste
pasta_imagens = 'imagens_testes'

# Obter todas as extensões de imagem comuns
extensoes = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']

# Listar todos os arquivos de imagem na pasta
arquivos_imagem = []
for ext in extensoes:
    arquivos_imagem.extend(Path(pasta_imagens).glob(f'*{ext}'))
    arquivos_imagem.extend(Path(pasta_imagens).glob(f'*{ext.upper()}'))

print(f"Encontradas {len(arquivos_imagem)} imagens para processar.\n")

# Processar cada imagem
for idx, caminho_imagem in enumerate(arquivos_imagem, 1):
    print(f"Processando imagem {idx}/{len(arquivos_imagem)}: {caminho_imagem.name}")
    
    # Carregar imagem
    img = cv2.imread(str(caminho_imagem))
    if img is None:
        print(f"Erro ao carregar imagem: {caminho_imagem}")
        continue
        
    h, w, _ = img.shape
    canvas = img.copy()
    
    total_frutos = 0
    
    # Processar fatias da imagem
    for y in range(0, h - slice_size + 1, slice_size - overlap):
        for x in range(0, w - slice_size + 1, slice_size - overlap):
            tile = img[y:y + slice_size, x:x + slice_size]
            
            results = model.predict(tile, conf=conf_threshold, imgsz=imgsz_inference, iou=0.3, verbose=False)
            
            for r in results:
                if r.masks is not None:
                    total_frutos += len(r.masks)
                    annotated_tile = r.plot(labels=False, boxes=False)
                    canvas[y:y + slice_size, x:x + slice_size] = annotated_tile
    
    # Adicionar texto com contagem na imagem
    texto = f"Contagem Final: {total_frutos} frutos"
    cv2.rectangle(canvas, (0, 0), (700, 100), (0, 0, 0), -1)
    cv2.putText(canvas, texto, (30, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 0), 4)
    
    # Salvar resultado na pasta Resultados_testes
    nome_arquivo_saida = f"{caminho_imagem.stem}_resultado{caminho_imagem.suffix}"
    caminho_saida = os.path.join('Resultados_testes', nome_arquivo_saida)
    cv2.imwrite(caminho_saida, canvas)
    
    print(f"  -> Frutos detectados: {total_frutos}")
    print(f"  -> Resultado salvo em: {caminho_saida}\n")

print("Processamento concluído!")

# Opcional: mostrar o último resultado
if arquivos_imagem:
    ultimo_caminho = os.path.join('Resultados_testes', f"{arquivos_imagem[-1].stem}_resultado{arquivos_imagem[-1].suffix}")
    ultima_imagem = cv2.imread(ultimo_caminho)
    if ultima_imagem is not None:
        cv2.namedWindow("Ultimo Resultado", cv2.WINDOW_NORMAL)
        cv2.imshow("Ultimo Resultado", ultima_imagem)
        print("Pressione qualquer tecla para fechar a última imagem...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()