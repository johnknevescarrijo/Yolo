from ultralytics import YOLO
import cv2
import numpy as np
from pathlib import Path

class CoffeeDetector:
    def __init__(self, model_path='models/best.pt'):
        self.model = YOLO(model_path)
        self.slice_size = 320
        self.overlap = 160
        self.conf_threshold = 0.02
        self.imgsz_inference = 1024
        self.iou = 0.3
    
    def process_image(self, image_path):
        """Processa uma imagem e retorna contagem e imagem anotada"""
        img = cv2.imread(str(image_path))
        if img is None:
            return None, 0
        
        h, w, _ = img.shape
        canvas = img.copy()
        total_frutos = 0
        
        # Processar fatias
        for y in range(0, h - self.slice_size + 1, self.slice_size - self.overlap):
            for x in range(0, w - self.slice_size + 1, self.slice_size - self.overlap):
                tile = img[y:y + self.slice_size, x:x + self.slice_size]
                
                results = self.model.predict(
                    tile, 
                    conf=self.conf_threshold, 
                    imgsz=self.imgsz_inference, 
                    iou=self.iou, 
                    verbose=False
                )
                
                for r in results:
                    if r.masks is not None:
                        total_frutos += len(r.masks)
                        annotated_tile = r.plot(labels=False, boxes=False)
                        canvas[y:y + self.slice_size, x:x + self.slice_size] = annotated_tile
        
        # Adicionar texto
        texto = f"Contagem Final: {total_frutos} frutos"
        cv2.rectangle(canvas, (0, 0), (700, 100), (0, 0, 0), -1)
        cv2.putText(canvas, texto, (30, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 0), 4)
        
        return canvas, total_frutos
    
    def process_batch(self, input_dir, output_dir):
        """Processa todas as imagens em um diretório"""
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        resultados = []
        extensoes = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        
        for ext in extensoes:
            for img_path in input_path.glob(f'*{ext}'):
                canvas, total = self.process_image(img_path)
                if canvas is not None:
                    output_file = output_path / f"{img_path.stem}_resultado{img_path.suffix}"
                    cv2.imwrite(str(output_file), canvas)
                    resultados.append({
                        'imagem': img_path.name,
                        'total_frutos': total,
                        'arquivo_saida': output_file.name
                    })
        
        return resultados