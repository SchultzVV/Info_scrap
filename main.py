from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
import cv2
import numpy as np
from typing import List, Dict, Optional
import tempfile
import os
import io
from PIL import Image

from detector import YOLODetector
from ocr_reader import OCRReader

app = FastAPI(
    title="Sistema de Detecção e Leitura de Preços",
    description="API para detectar preços e extrair texto usando YOLO + OCR",
    version="2.0.0"
)

# Inicializa os modelos
print("🚀 Inicializando modelos...")
detector = YOLODetector()
ocr_reader = OCRReader()
print("✅ Modelos carregados com sucesso!")


@app.get("/")
async def root():
    """Endpoint raiz com informações da API"""
    return {
        "message": "Sistema de Detecção de Preços - YOLO + OCR",
        "version": "2.0.0",
        "endpoints": {
            "/": "GET - Informações da API",
            "/health": "GET - Verificar saúde da API",
            "/detect-and-extract": "POST - Detecta objeto e extrai texto via OCR (NOVO)",
            "/detect-only": "POST - Apenas detecta objetos na imagem"
        }
    }


@app.get("/health")
async def health():
    """Verificar saúde da API"""
    return {
        "status": "healthy",
        "detector": "loaded",
        "ocr": "loaded"
    }


@app.post("/detect-and-extract")
async def detect_and_extract(file: UploadFile = File(...)):
    """
    Detecta objetos na imagem usando YOLO e extrai texto do recorte via OCR
    
    Pipeline:
    1. Recebe a imagem
    2. Passa pela detecção YOLO
    3. Recorta a ROI (Region of Interest) detectada
    4. Aplica OCR no recorte
    5. Retorna texto e informações da detecção
    
    Args:
        file: Arquivo de imagem (PNG, JPG, JPEG)
    
    Returns:
        JSON com:
        - detections: Lista de objetos detectados
        - extracted_texts: Texto extraído de cada detecção
        - success: Status da operação
    """
    try:
        # Valida o tipo de arquivo
        if not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="O arquivo deve ser uma imagem")
        
        # Lê a imagem
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Converte para numpy array (BGR para OpenCV)
        if image.mode != "RGB":
            image = image.convert("RGB")
        image_np = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Detecta objetos com YOLO
        detections = detector.detect(image_np)
        
        if not detections:
            return {
                "success": True,
                "message": "Nenhum objeto detectado na imagem",
                "detections": [],
                "extracted_texts": []
            }
        
        # Processa cada detecção
        extracted_texts = []
        
        for idx, detection in enumerate(detections):
            try:
                # Extrai coordenadas da bounding box
                x1, y1, x2, y2 = detection['bbox']
                
                # Garante que as coordenadas estão dentro da imagem
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(image_np.shape[1], x2)
                y2 = min(image_np.shape[0], y2)
                
                # Recorta a ROI da imagem
                roi = image_np[y1:y2, x1:x2]
                
                # Verifica se a ROI é válida
                if roi.size == 0:
                    extracted_texts.append({
                        "detection_idx": idx,
                        "confidence": detection['confidence'],
                        "class": detection['class'],
                        "bbox": [x1, y1, x2, y2],
                        "error": "ROI inválida"
                    })
                    continue
                
                # Aplica OCR no recorte
                ocr_result = ocr_reader.read_text(roi)
                
                # Monta resposta
                extracted_texts.append({
                    "detection_idx": idx,
                    "confidence": detection['confidence'],
                    "class": detection['class'],
                    "bbox": [x1, y1, x2, y2],
                    "text": ocr_result.get('text', ''),
                    "price_value": ocr_result.get('price_value'),
                    "ocr_confidence": ocr_result.get('avg_confidence', 0)
                })
                
            except Exception as e:
                extracted_texts.append({
                    "detection_idx": idx,
                    "error": f"Erro ao processar detecção: {str(e)}"
                })
        
        return {
            "success": True,
            "total_detections": len(detections),
            "detections": detections,
            "extracted_texts": extracted_texts,
            "image_size": {"width": image_np.shape[1], "height": image_np.shape[0]}
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro ao processar imagem: {str(e)}")


@app.post("/detect-only")
async def detect_only(file: UploadFile = File(...)):
    """
    Apenas detecta objetos na imagem usando YOLO (sem OCR)
    
    Args:
        file: Arquivo de imagem (PNG, JPG, JPEG)
    
    Returns:
        JSON com as detecções (bounding boxes, confiança, classe)
    """
    try:
        # Valida o tipo de arquivo
        if not file.content_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="O arquivo deve ser uma imagem")
        
        # Lê a imagem
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Converte para numpy array (BGR para OpenCV)
        if image.mode != "RGB":
            image = image.convert("RGB")
        image_np = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Detecta objetos com YOLO
        detections = detector.detect(image_np)
        
        if not detections:
            return {
                "success": True,
                "message": "Nenhum objeto detectado na imagem",
                "detections": []
            }
        
        return {
            "success": True,
            "total_detections": len(detections),
            "detections": detections,
            "image_size": {"width": image_np.shape[1], "height": image_np.shape[0]}
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro ao processar imagem: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
