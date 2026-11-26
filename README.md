# Clasificador de fallas en impresión 3D FDM con base en redes neuronales convolucionales (MobileNetV3) con servicio web y dashboard

Trabajo final — Diplomado en Inteligencia Artificial y Ciencia de Datos, UCB San Pablo.
Autor: Jorge Luis Estrada Guerra.

## Repositorio

El código fuente se mantiene en un repositorio Git: https://github.com/jorgestrada1/clasificador-fallas-impresion-3d

Este archivo comprimido contiene todo el código del repositorio, además del modelo entrenado, el dataset y los videos de prueba.

## Estructura

```
data/videos/ok|falla/                 Videos propios de impresiones (opcional)
data/publicos/                        Fuentes públicas; se descargan con src/importar_publicos.py
data/prueba_propia/                   Videos propios (una falla real y una impresión normal) usados como prueba externa
data/dataset/ok|falla/                Imágenes extraídas de los videos
data/metadatos.csv                    Una fila por imagen (clase, tipo de falla, impresora, video...)
src/extraer_frames.py                 Convierte videos propios en imágenes etiquetadas
src/importar_publicos.py              Descarga e integra las fuentes públicas (Kim et al., 2022; Roboflow 3Dprinting v6)
src/prueba_video.py                   Prueba externa del modelo sobre videos propios (genera model/prueba_video.json y la figura 19)
notebooks/01_deteccion_fallas_3d.ipynb  EDA, preprocesamiento, modelado, ajuste y evaluación
reports/figures/                      Gráficos generados por el notebook
model/preentrenado/                   Pesos de MobileNetV3-Large preentrenada en ImageNet
model/mobilenetv3_fallas3d.onnx       Modelo final para el servicio (ONNX)
model/mobilenetv3_fallas3d.pt         Pesos del modelo final (PyTorch)
model/metricas_modelo.json            Métricas, hiperparámetros y curvas para el dashboard
model/ejemplos/                       Imágenes del conjunto de prueba para la demostración
service/app/                          API FastAPI + dashboard web
Dockerfile                            Imagen del servicio
```

## 1. Instalación

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt        # entorno completo (entrenamiento + servicio)
# solo para ejecutar el servicio:  pip install -r service/requirements.txt
```

## 2. Reconstruir el dataset y reentrenar (opcional; el modelo ya viene incluido)

```bash
python src/extraer_frames.py --cada 1.0     # solo si hay videos propios en data/videos/
python src/importar_publicos.py             # descarga las fuentes públicas (requiere git e internet)
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_deteccion_fallas_3d.ipynb
```

El presupuesto de cómputo se ajusta con variables de entorno: `TF3D_TRIALS` (combinaciones del Random Search),
`TF3D_EPOCAS_TRIAL` (épocas por combinación) y `TF3D_EPOCAS_FINAL` (épocas máximas del entrenamiento final).

## 3. Levantar el servicio

```bash
cd service
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- Dashboard: http://localhost:8000/
- Documentación interactiva de la API (Swagger): http://localhost:8000/docs
- Documentación alternativa (ReDoc): http://localhost:8000/redoc

Con Docker:
```bash
docker build -t fallas-impresion-3d .
docker run -p 8000:8000 fallas-impresion-3d
```

## 4. Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| GET | /api/salud | Estado del servicio y modelo cargado |
| GET | /api/modelo/metricas | Métricas de entrenamiento/validación/prueba, hiperparámetros, curvas |
| POST | /api/predecir | Predicción sobre una imagen (multipart/form-data) |
| POST | /api/predecir/lote | Predicción sobre varias imágenes |
| GET | /api/ejemplos | Lista de imágenes de ejemplo del conjunto de prueba |
| GET | /api/predicciones | Historial de predicciones |
| GET | /api/predicciones/estadisticas | Resumen del historial |
| DELETE | /api/predicciones | Borra el historial |

Ejemplo:
```bash
curl -X POST http://localhost:8000/api/predecir -F "imagen=@foto_impresion.jpg" -F "impresora=Bambu Lab A1"
```

Variables de entorno del servicio: `MODEL_DIR` (carpeta del modelo), `DB_PATH` (archivo SQLite del historial),
`CAPTURAS_DIR` (carpeta de miniaturas).

## Fuentes de datos

- Kim, H., Lee, H., & Ahn, S.-H. (2022). FDM Process Image Dataset v1. https://github.com/hyungjungkim/systematic-deep-transfer-learning-for-fdm-defect-detection
- additive-manufacturing-qa (2025). 3Dprinting v6, Roboflow Universe (dominio público). https://universe.roboflow.com/additive-manufacturing-qa/3dprinting/dataset/6


## Prueba externa con videos propios

```bash
python src/prueba_video.py data/prueba_propia/a1_falla_real_01.avi --inicio-falla 34 \
    --normal data/prueba_propia/a1_normal_01.avi --impresora "Bambu Lab A1"
```

Los dos videos (una falla real y una impresión normal completa) no participaron en el entrenamiento. Para la demostración en el dashboard (fuente Archivo de video) se incluyen versiones ralentizadas: a1_normal_01_demo.mp4 y a1_falla_real_01_demo.mp4.
