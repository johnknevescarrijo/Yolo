
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from ultralytics import YOLO
import cv2
import tempfile
import os
import shutil
from pathlib import Path

app = FastAPI(title="Coffee Fruit Detection API", version="1.0.0")

print("="*60)
print("🚀 INICIANDO COFFEE DETECTOR API")
print(f"📁 Diretório atual: {os.getcwd()}")
print(f"📁 Modelo existe: {os.path.exists('models/best.pt')}")

# Carregar modelo diretamente
try:
    model = YOLO('models/best.pt')
    print("✅ Modelo carregado com sucesso!")
except Exception as e:
    print(f"❌ Erro ao carregar modelo: {e}")
    model = None

# Configurações de processamento
SLICE_SIZE = 320
OVERLAP = 160
CONF_THRESHOLD = 0.02
IMGSZ_INFERENCE = 1024
IOU = 0.3

def process_image(image_path):
    """Processa uma imagem e retorna (imagem_anotada, total_frutos)"""
    if model is None:
        return None, 0
    
    img = cv2.imread(str(image_path))
    if img is None:
        return None, 0
    
    h, w, _ = img.shape
    canvas = img.copy()
    total_frutos = 0
    
    # Processar fatias
    for y in range(0, h - SLICE_SIZE + 1, SLICE_SIZE - OVERLAP):
        for x in range(0, w - SLICE_SIZE + 1, SLICE_SIZE - OVERLAP):
            tile = img[y:y + SLICE_SIZE, x:x + SLICE_SIZE]
            
            results = model.predict(
                tile,
                conf=CONF_THRESHOLD,
                imgsz=IMGSZ_INFERENCE,
                iou=IOU,
                verbose=False
            )
            
            for r in results:
                if r.masks is not None:
                    total_frutos += len(r.masks)
                    annotated_tile = r.plot(labels=False, boxes=False)
                    canvas[y:y + SLICE_SIZE, x:x + SLICE_SIZE] = annotated_tile
    
    # Adicionar texto
    texto = f"Total: {total_frutos} frutos"
    cv2.rectangle(canvas, (0, 0), (500, 80), (0, 0, 0), -1)
    cv2.putText(canvas, texto, (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    
    return canvas, total_frutos

# Criar pasta para uploads
UPLOAD_DIR = Path("/tmp/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

@app.get("/")
async def root():
    return {
        "message": "Coffee Fruit Detection API",
        "status": "online",
        "model_loaded": model is not None,
        "endpoints": ["/detect", "/detect-batch", "/health"]
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

@app.post("/detect")
async def detect_fruits(file: UploadFile = File(...)):
    """Detecta frutos em uma única imagem"""
    
    if model is None:
        raise HTTPException(status_code=500, detail="Modelo não carregado")
    
    temp_path = None
    result_path = None
    
    try:
        # Salvar arquivo temporário
        temp_path = UPLOAD_DIR / file.filename
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Processar imagem
        canvas, total = process_image(temp_path)
        
        if canvas is None:
            raise HTTPException(status_code=400, detail="Erro ao processar imagem")
        
        # Salvar resultado
        result_path = UPLOAD_DIR / f"resultado_{file.filename}"
        cv2.imwrite(str(result_path), canvas)
        
        return FileResponse(
            result_path,
            media_type="image/jpeg",
            filename=f"resultado_{file.filename}",
            headers={"X-Total-Fruits": str(total)}
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except:
                pass

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
