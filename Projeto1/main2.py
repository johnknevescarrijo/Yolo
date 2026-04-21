import cv2
from ultralytics import YOLO
import numpy as np

# 1. Carrega o seu modelo Small (o que deu 291 frutos)
model = YOLO('best.pt')

# 2. Carrega a imagem
img_path = 'frame_001071.jpg'
img = cv2.imread(img_path)
h, w, _ = img.shape

# Criamos um canvas (tela) para desenhar os resultados
canvas = img.copy()

# --- CONFIGURAÇÃO QUE GEROU OS 291 FRUTOS ---
slice_size = 320       
overlap = 160          
conf_threshold = 0.03  
imgsz_inference = 1024 
# -------------------------------------------

total_frutos = 0
print("Processando fatias e desenhando máscaras... Aguarde.")

for y in range(0, h - slice_size + 1, slice_size - overlap):
    for x in range(0, w - slice_size + 1, slice_size - overlap):
        # Recorta a fatia
        tile = img[y:y + slice_size, x:x + slice_size]
        
        # Predição na fatia
        results = model.predict(tile, conf=conf_threshold, imgsz=imgsz_inference,iou=0.3, verbose=False)
        
        for r in results:
            if r.masks is not None:
                total_frutos += len(r.masks)
                
                # Gera a imagem da fatia com as máscaras coloridas
                # labels=False e boxes=False deixam o visual mais limpo (só as máscaras)
                annotated_tile = r.plot(labels=False, boxes=False)
                
                # Cola a fatia processada de volta no canvas principal
                canvas[y:y + slice_size, x:x + slice_size] = annotated_tile

# 3. Escreve o resultado final na imagem
texto = f"Contagem Final: {total_frutos} frutos"
cv2.rectangle(canvas, (0, 0), (600, 100), (0, 0, 0), -1)
cv2.putText(canvas, texto, (30, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 0), 4)

# 4. Salva o resultado final em disco (importante para o GitHub!)
cv2.imwrite('resultado_final_291_frutos.jpg', canvas)

# 5. Exibe a imagem na tela
cv2.namedWindow("Resultado Final - Coffee Counter", cv2.WINDOW_NORMAL)
cv2.imshow("Resultado Final - Coffee Counter", canvas)

print(f"\nSucesso! Imagem salva como 'resultado_final_291_frutos.jpg'")
print(f"Total visualizado: {total_frutos}")

cv2.waitKey(0)
cv2.destroyAllWindows()