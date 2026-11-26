"""Convierte los videos de impresiones en el dataset de imágenes.

Estructura esperada de entrada:
    data/videos/ok/*.mp4        videos de impresiones normales
    data/videos/falla/*.mp4     videos de impresiones con falla
El nombre del archivo puede indicar impresora y tipo de falla, separados por guion bajo:
    a1_espagueti_01.mp4, ender_warping_02.mp4, a1_normal_03.mp4
También se aceptan fotos sueltas (.jpg/.png) en las mismas carpetas.

Salida:
    data/dataset/<clase>/<video>_<n>.jpg     fotogramas a 1 cada `--cada` segundos
    data/metadatos.csv                       una fila por imagen

Uso:
    python src/extraer_frames.py --cada 1.0
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
VIDEOS = RAIZ / "data" / "videos"
SALIDA = RAIZ / "data" / "dataset"
EXT_VIDEO = {".mp4", ".mov", ".avi", ".mkv", ".3gp", ".webm"}
EXT_FOTO = {".jpg", ".jpeg", ".png", ".webp"}
FALLAS = ["espagueti", "warping", "stringing", "desprendimiento", "capas"]
IMPRESORAS = {"a1": "Bambu Lab A1", "bambu": "Bambu Lab A1", "ender": "Ender 3 Pro"}
LADO_MAX = 640  # se guarda reducido: el modelo usa 224 px y así el dataset pesa poco


def nitidez(img) -> float:
    """Varianza del laplaciano: valores bajos indican imagen movida o desenfocada."""
    return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def reducir(img):
    h, w = img.shape[:2]
    f = LADO_MAX / max(h, w)
    return cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA) if f < 1 else img


def etiquetas(nombre: str, clase: str):
    n = nombre.lower()
    impresora = next((v for k, v in IMPRESORAS.items() if k in n), "No indicada")
    tipo = next((f for f in FALLAS if f in n), "sin especificar") if clase == "falla" else "normal"
    return impresora, tipo


def procesar(cada: float, umbral_nitidez: float, umbral_dup: float):
    filas = []
    for clase in ("ok", "falla"):
        carpeta = VIDEOS / clase
        destino = SALIDA / clase
        destino.mkdir(parents=True, exist_ok=True)
        for archivo in sorted(carpeta.glob("*")) if carpeta.exists() else []:
            ext = archivo.suffix.lower()
            impresora, tipo = etiquetas(archivo.stem, clase)
            base = dict(clase=clase, tipo_falla=tipo, impresora=impresora, video=archivo.stem)
            if ext in EXT_FOTO:
                img = cv2.imread(str(archivo))
                if img is None:
                    continue
                img = reducir(img)
                out = destino / f"{archivo.stem}.jpg"
                cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                filas.append({**base, "archivo": f"{clase}/{out.name}", "segundo": 0.0, "ancho": img.shape[1],
                              "alto": img.shape[0], "nitidez": round(nitidez(img), 1), "origen": "foto"})
            elif ext in EXT_VIDEO:
                cap = cv2.VideoCapture(str(archivo))
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                paso = max(1, round(fps * cada))
                i = guardados = descartados = 0
                previo = None
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if i % paso == 0:
                        frame = reducir(frame)
                        nit = nitidez(frame)
                        mini = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (32, 32)).astype(np.float32)
                        # se descartan fotogramas movidos y casi idénticos al anterior guardado
                        duplicado = previo is not None and float(np.abs(mini - previo).mean()) < umbral_dup
                        if nit >= umbral_nitidez and not duplicado:
                            out = destino / f"{archivo.stem}_{guardados:04d}.jpg"
                            cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                            filas.append({**base, "archivo": f"{clase}/{out.name}", "segundo": round(i / fps, 2),
                                          "ancho": frame.shape[1], "alto": frame.shape[0],
                                          "nitidez": round(nit, 1), "origen": "video"})
                            previo = mini
                            guardados += 1
                        else:
                            descartados += 1
                    i += 1
                cap.release()
                print(f"{clase:6s} {archivo.name:40s} {guardados:4d} imágenes ({descartados} descartadas)")
    campos = ["archivo", "clase", "tipo_falla", "impresora", "video", "segundo", "ancho", "alto", "nitidez", "origen"]
    with open(RAIZ / "data" / "metadatos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)
    print(f"\nTotal: {len(filas)} imágenes -> data/metadatos.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cada", type=float, default=1.0, help="segundos entre fotogramas (por defecto 1.0)")
    p.add_argument("--nitidez", type=float, default=15.0, help="nitidez mínima para conservar un fotograma")
    p.add_argument("--duplicado", type=float, default=2.0, help="diferencia media mínima respecto al fotograma previo")
    a = p.parse_args()
    procesar(a.cada, a.nitidez, a.duplicado)
