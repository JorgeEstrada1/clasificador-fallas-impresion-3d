"""API REST de detección de fallas en impresión 3D + dashboard web.

Ejecutar desde la carpeta service/:
    uvicorn app.main:app --host 0.0.0.0 --port 8000
Dashboard: http://localhost:8000/        Documentación interactiva: http://localhost:8000/docs
"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import db
from .modelo import EJEMPLOS, Predictor, abrir

STATIC = Path(__file__).parent / "static"
MAX_BYTES = 12 * 1024 * 1024
estado = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init()
    estado["predictor"] = Predictor()
    yield


app = FastAPI(
    title="API de Detección de Fallas en Impresión 3D",
    description="Servicio que consume una red neuronal convolucional (MobileNetV3-Large con transfer learning, "
                "exportada a ONNX) para estimar, a partir de una imagen de la pieza, la probabilidad de que una "
                "impresión 3D FDM esté fallando.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None,  # Swagger UI se sirve con archivos locales (funciona sin internet)
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class Calidad(BaseModel):
    brillo: float
    nitidez: float
    avisos: list[str]


class Prediccion(BaseModel):
    id: int
    probabilidad_falla: float
    prediccion: int
    nivel_riesgo: Literal["BAJO", "MEDIO", "ALTO"]
    umbral: float
    calidad: Calidad
    miniatura: str


async def leer_imagen(archivo: UploadFile):
    datos = await archivo.read()
    if len(datos) > MAX_BYTES:
        raise HTTPException(413, "La imagen supera los 12 MB")
    try:
        return abrir(datos)
    except Exception:
        raise HTTPException(422, f"'{archivo.filename}' no es una imagen válida (use JPG, PNG o WEBP)")


def etiqueta_desde_nombre(nombre: Optional[str]) -> Optional[int]:
    """Los ejemplos del conjunto de prueba se llaman 'falla__...' u 'ok__...'."""
    n = (nombre or "").lower()
    return 1 if n.startswith("falla__") else 0 if n.startswith("ok__") else None


@app.get("/api/salud", tags=["Sistema"], summary="Estado del servicio")
def salud():
    info = estado["predictor"].info
    return {"estado": "ok", "modelo": info["modelo"], "entrenado": info["fecha_entrenamiento"],
            "umbral": info["umbral"]}


@app.get("/api/modelo/metricas", tags=["Modelo"], summary="Métricas de entrenamiento, validación y prueba")
def metricas_modelo():
    return estado["predictor"].info


@app.post("/api/predecir", response_model=Prediccion, tags=["Predicción"], summary="Predicción sobre una imagen")
async def predecir(
    imagen: UploadFile = File(..., description="Foto o fotograma de la pieza en impresión (JPG, PNG o WEBP)"),
    impresora: Optional[str] = Form(None, description="Identificador libre de la impresora"),
    origen: str = Form("foto", description="foto, camara, video o ejemplo"),
    falla_real: Optional[int] = Form(None, ge=0, le=1, description="Etiqueta real, si se conoce"),
):
    img = await leer_imagen(imagen)
    salida = estado["predictor"].predecir([img])[0]
    if falla_real is None:
        falla_real = etiqueta_desde_nombre(imagen.filename)
    pid = db.guardar(img, salida, impresora, origen, imagen.filename, falla_real)
    return {"id": pid, **salida, "miniatura": f"/capturas/{pid:06d}.jpg"}


@app.post("/api/predecir/lote", tags=["Predicción"], summary="Predicción sobre varias imágenes")
async def predecir_lote(
    imagenes: list[UploadFile] = File(..., description="Una o varias imágenes"),
    impresora: Optional[str] = Form(None),
):
    if len(imagenes) > 100:
        raise HTTPException(413, "Máximo 100 imágenes por lote")
    imgs = [await leer_imagen(a) for a in imagenes]
    salidas = estado["predictor"].predecir(imgs)
    resultados = []
    for a, img, s in zip(imagenes, imgs, salidas):
        pid = db.guardar(img, s, impresora, "lote", a.filename, etiqueta_desde_nombre(a.filename))
        resultados.append({"id": pid, "archivo": a.filename, **s, "miniatura": f"/capturas/{pid:06d}.jpg"})
    return {"procesadas": len(resultados), "alertas": sum(r["prediccion"] for r in resultados), "resultados": resultados}


@app.get("/api/ejemplos", tags=["Predicción"], summary="Imágenes de ejemplo del conjunto de prueba")
def ejemplos():
    return sorted(p.name for p in EJEMPLOS.glob("*.jpg")) if EJEMPLOS.exists() else []


@app.get("/api/ejemplos/{nombre}", tags=["Predicción"], include_in_schema=False)
def ejemplo(nombre: str):
    ruta = EJEMPLOS / Path(nombre).name
    if not ruta.exists():
        raise HTTPException(404, "Ejemplo no encontrado")
    return FileResponse(ruta, media_type="image/jpeg")


@app.get("/api/predicciones", tags=["Historial"], summary="Historial de predicciones")
def historial(limite: int = 200):
    return db.listar(limite)


@app.get("/api/predicciones/estadisticas", tags=["Historial"], summary="Resumen del historial")
def estadisticas():
    return db.estadisticas()


@app.delete("/api/predicciones", tags=["Historial"], summary="Borrar historial")
def borrar():
    db.borrar()
    return {"ok": True}


@app.get("/capturas/{nombre}", include_in_schema=False)
def captura(nombre: str):
    ruta = db.CAPTURAS / Path(nombre).name
    if not ruta.exists():
        raise HTTPException(404, "Miniatura no encontrada")
    return FileResponse(ruta, media_type="image/jpeg")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/docs", include_in_schema=False)
def swagger():
    return get_swagger_ui_html(openapi_url=app.openapi_url, title=app.title + " — Documentación",
                               swagger_js_url="/static/swagger-ui-bundle.js", swagger_css_url="/static/swagger-ui.css")


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC / "index.html")
