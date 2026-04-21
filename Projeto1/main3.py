import cv2
from ultralytics import YOLO
import numpy as np

model = YOLO('best.pt')
img = cv2.imread('frame_001071.jpg')
h, w, _ = img.shape
canvas = img.copy()

# --- CONFIGURAÇÃO REVISADA ---
slice_size = 320       
overlap = 160          
conf_threshold = 0.02  # Reduzi um pouco mais para tentar "pescar" os frutos da sombra
imgsz_inference = 1024 
# -------------------------------------------

total_frutos = 0
print("Processando fatias com IOU ajustado... Aguarde.")

for y in range(0, h - slice_size + 1, slice_size - overlap):
    for x in range(0, w - slice_size + 1, slice_size - overlap):
        tile = img[y:y + slice_size, x:x + slice_size]
        
        # Inserido o parâmetro iou=0.3
        # O iou menor (0.3) permite que objetos muito próximos não sejam deletados pelo algoritmo
        results = model.predict(tile, conf=conf_threshold, imgsz=imgsz_inference, iou=0.3, verbose=False)
        
        for r in results:
            if r.masks is not None:
                total_frutos += len(r.masks)
                annotated_tile = r.plot(labels=False, boxes=False)
                canvas[y:y + slice_size, x:x + slice_size] = annotated_tile

texto = f"Contagem Final: {total_frutos} frutos"
cv2.rectangle(canvas, (0, 0), (700, 100), (0, 0, 0), -1)
cv2.putText(canvas, texto, (30, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 0), 4)

cv2.imwrite('resultado_final_ajustado.jpg', canvas)
cv2.namedWindow("Resultado Final - IOU 0.3", cv2.WINDOW_NORMAL)
cv2.imshow("Resultado Final - IOU 0.3", canvas)

print(f"\nSucesso! Total visualizado: {total_frutos}")
cv2.waitKey(0)
cv2.destroyAllWindows()