"""Carga del modelo ONNX, preprocesamiento de imágenes e inferencia."""
import io
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.getenv("MODEL_DIR", BASE / "model"))
ONNX_PATH = MODEL_DIR / "mobilenetv3_fallas3d.onnx"
METRICS_PATH = MODEL_DIR / "metricas_modelo.json"
EJEMPLOS = MODEL_DIR / "ejemplos"


def abrir(datos: bytes) -> Image.Image:
    """Abre la imagen respetando la orientación EXIF del celular."""
    return ImageOps.exif_transpose(Image.open(io.BytesIO(datos))).convert("RGB")


def calidad(img: Image.Image) -> dict:
    """Indicadores simples de calidad de captura, para advertir al usuario."""
    g = np.asarray(img.convert("L").resize((256, 256)), dtype=np.float32)
    lap = g[1:-1, 1:-1] * -4 + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    brillo, nitidez = float(g.mean()), float(lap.var())
    avisos = []
    if brillo < 40:
        avisos.append("Imagen muy oscura: mejore la iluminación")
    if brillo > 225:
        avisos.append("Imagen sobreexpuesta")
    if nitidez < 20:
        avisos.append("Imagen borrosa o movida")
    return {"brillo": round(brillo, 1), "nitidez": round(nitidez, 1), "avisos": avisos}


class Predictor:
    def __init__(self):
        self.sesion = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
        with open(METRICS_PATH, encoding="utf-8") as f:
            self.info = json.load(f)
        e = self.info["entrada"]
        self.tam, self.red = e["tam"], e["redimension"]
        self.media = np.array(e["media"], dtype=np.float32)
        self.desv = np.array(e["desv"], dtype=np.float32)
        self.umbral = float(self.info["umbral"])

    def preprocesar(self, img: Image.Image) -> np.ndarray:
        """Mismo preprocesamiento que en evaluación: lado menor a 256 px, recorte central 224, normalización ImageNet."""
        w, h = img.size
        f = self.red / min(w, h)
        img = img.resize((max(self.tam, round(w * f)), max(self.tam, round(h * f))), Image.BICUBIC)
        w, h = img.size
        izq, sup = (w - self.tam) // 2, (h - self.tam) // 2
        x = np.asarray(img.crop((izq, sup, izq + self.tam, sup + self.tam)), dtype=np.float32) / 255.0
        return ((x - self.media) / self.desv).transpose(2, 0, 1)

    def predecir(self, imagenes: list[Image.Image]) -> list[dict]:
        lote = np.stack([self.preprocesar(i) for i in imagenes]).astype(np.float32)
        prob = self.sesion.run(None, {"imagen": lote})[0][:, 1]
        res = []
        for img, p in zip(imagenes, prob):
            p = float(p)
            nivel = "ALTO" if p >= self.umbral else "MEDIO" if p >= self.umbral / 2 else "BAJO"
            res.append({"probabilidad_falla": round(p, 4), "prediccion": int(p >= self.umbral), "nivel_riesgo": nivel,
                        "umbral": self.umbral, "calidad": calidad(img)})
        return res
