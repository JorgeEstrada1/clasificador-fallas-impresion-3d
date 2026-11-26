"""Incorpora al dataset las imágenes de fuentes públicas y las combina con las imágenes propias.

Fuentes públicas (se descargan de GitHub si no están en data/publicos/):
  1. FDM Process Image Dataset v1 — Kim, Lee y Ahn (2022), Seoul National University.
     https://github.com/hyungjungkim/systematic-deep-transfer-learning-for-fdm-defect-detection
     327 imágenes: 161 normales y 166 con error tipo espagueti.
  2. 3Dprinting v6 — Roboflow Universe, espacio de trabajo additive-manufacturing-qa (dominio público).
     https://universe.roboflow.com/additive-manufacturing-qa/3dprinting/dataset/6
     Exportación con 3 versiones aumentadas por imagen; aquí se conserva solo una versión por imagen original.

Las imágenes propias se generan antes con src/extraer_frames.py (data/metadatos.csv).

Uso:
    python src/extraer_frames.py          # solo si hay videos propios en data/videos/
    python src/importar_publicos.py
"""
import csv
import subprocess
from pathlib import Path

import cv2

RAIZ = Path(__file__).resolve().parents[1]
PUB = RAIZ / "data" / "publicos"
SALIDA = RAIZ / "data" / "dataset"
META = RAIZ / "data" / "metadatos.csv"
LADO_MAX = 640
CAMPOS = ["archivo", "clase", "tipo_falla", "impresora", "video", "segundo", "ancho", "alto", "nitidez", "origen", "fuente"]
REPOS = {
    "kim2022": "https://github.com/hyungjungkim/systematic-deep-transfer-learning-for-fdm-defect-detection",
    "roboflow_3dprinting_v6": "https://github.com/p3rc1va1/3D-Print-Failure-Detection",
}
F_KIM, F_ROBO, F_PROPIA = "Kim et al. (2022)", "Roboflow 3Dprinting v6", "Propia"


def descargar():
    PUB.mkdir(parents=True, exist_ok=True)
    for nombre, url in REPOS.items():
        if not (PUB / nombre).exists():
            print("Descargando", url)
            subprocess.run(["git", "clone", "-q", "--depth", "1", url, str(PUB / nombre)], check=True)


def guardar(origen: Path, clase: str, nombre: str):
    img = cv2.imread(str(origen))
    if img is None:
        return None
    h, w = img.shape[:2]
    f = LADO_MAX / max(h, w)
    if f < 1:
        img = cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
    destino = SALIDA / clase / f"{nombre}.jpg"
    destino.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destino), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    nit = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
    return {"archivo": f"{clase}/{destino.name}", "clase": clase, "segundo": 0.0, "ancho": img.shape[1],
            "alto": img.shape[0], "nitidez": round(float(nit), 1), "origen": "foto"}


def importar():
    filas = []
    # 1) Kim et al. (2022): carpetas train/valid/test con success/failure (se ignora su partición original)
    base = PUB / "kim2022" / "dataset" / "FDM_Process_Image_Dataset_v1"
    n = 0
    for sub, clase, tipo in (("success", "ok", "normal"), ("failure", "falla", "espagueti")):
        for ruta in sorted(base.glob(f"*/{sub}/*")):
            r = guardar(ruta, clase, f"kim_{sub}_{n:04d}")
            if r:
                filas.append({**r, "tipo_falla": tipo, "impresora": "Diversas (fuente pública)", "video": f"kim_{n:04d}", "fuente": F_KIM})
                n += 1
    # 2) Roboflow: una sola versión por imagen original; etiqueta vacía = sin falla
    base = PUB / "roboflow_3dprinting_v6" / "content" / "3Dprinting-6"
    vistos, m = set(), 0
    for ruta in sorted(base.glob("*/images/*.jpg")):
        original = ruta.name.split(".rf.")[0]
        if original in vistos:
            continue
        vistos.add(original)
        etiqueta = ruta.parent.parent / "labels" / (ruta.stem + ".txt")
        falla = etiqueta.exists() and etiqueta.stat().st_size > 0
        clase = "falla" if falla else "ok"
        r = guardar(ruta, clase, f"robo_{m:04d}")
        if r:
            filas.append({**r, "tipo_falla": "sin especificar" if falla else "normal", "impresora": "Diversas (fuente pública)",
                          "video": f"robo_{m:04d}", "fuente": F_ROBO})
            m += 1
    return filas


if __name__ == "__main__":
    descargar()
    propias = []
    if META.exists():
        with open(META, encoding="utf-8") as f:
            propias = [{**r, "fuente": r.get("fuente") or F_PROPIA} for r in csv.DictReader(f) if (r.get("fuente") or F_PROPIA) == F_PROPIA]
    publicas = importar()
    with open(META, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        w.writeheader()
        w.writerows(propias + publicas)
    from collections import Counter
    for (fu, cl), k in sorted(Counter((r["fuente"], r["clase"]) for r in propias + publicas).items()):
        print(f"{fu:26s} {cl:6s} {k:5d}")
    print(f"Total: {len(propias) + len(publicas)} imágenes -> data/metadatos.csv")
