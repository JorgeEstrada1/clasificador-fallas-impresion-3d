"""Prueba externa del modelo sobre un video propio que no participó en el entrenamiento.

Aplica el modelo ONNX a cada fotograma del video, compara con la etiqueta (normal antes del inicio de la
falla, falla después) y simula la regla de alarma por persistencia del servicio (3 de las últimas 5 capturas).

Uso:
    python src/prueba_video.py data/prueba_propia/a1_falla_real_01.avi --inicio-falla 34 \
        --normal data/prueba_propia/a1_normal_01.avi --impresora "Bambu Lab A1"
El video opcional --normal es una impresión completa sin fallas: mide las falsas alarmas.
Salida: model/prueba_video.json y reports/figures/fig19_prueba_video.png
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "service"))
from app.modelo import Predictor  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("video")
p.add_argument("--inicio-falla", type=int, required=True, help="índice del primer fotograma con falla visible")
p.add_argument("--impresora", default="Bambu Lab A1")
p.add_argument("--normal", default=None, help="video propio de una impresión normal completa")
a = p.parse_args()

pred = Predictor()


def analizar(ruta):
    """Devuelve los fotogramas del video y la probabilidad de falla de cada uno."""
    cap = cv2.VideoCapture(ruta)
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    pr = []
    for i in range(0, len(fr), 16):
        pr += [r["probabilidad_falla"] for r in pred.predecir([Image.fromarray(f) for f in fr[i:i + 16]])]
    return fr, np.array(pr)


def persistencia(sobre):
    """Regla del servicio: alarma si 3 de las últimas 5 capturas superan el umbral."""
    return np.array([sobre[max(0, i - 4):i + 1].sum() >= 3 for i in range(len(sobre))])


frames, prob = analizar(a.video)
n, u, ini = len(prob), pred.umbral, a.inicio_falla
y = (np.arange(n) >= ini).astype(int)
yhat = (prob >= u).astype(int)
# alarma por persistencia: 3 de las últimas 5 capturas sobre el umbral
alarma = persistencia(yhat)
primera = int(np.argmax(alarma)) if alarma.any() else None
res = {
    "video": Path(a.video).name, "impresora": a.impresora, "fotogramas": n, "ancho": frames[0].shape[1], "alto": frames[0].shape[0],
    "inicio_falla": ini, "normales": int((y == 0).sum()), "con_falla": int(y.sum()), "umbral": u,
    "vp": int(((y == 1) & (yhat == 1)).sum()), "fn": int(((y == 1) & (yhat == 0)).sum()),
    "fp": int(((y == 0) & (yhat == 1)).sum()), "vn": int(((y == 0) & (yhat == 0)).sum()),
    "precision": float(precision_score(y, yhat)), "recall": float(recall_score(y, yhat)), "f1": float(f1_score(y, yhat)),
    "roc_auc": float(roc_auc_score(y, prob)), "pr_auc": float(average_precision_score(y, prob)),
    "prob_media_normal": float(prob[y == 0].mean()), "prob_max_normal": float(prob[y == 0].max()),
    "prob_media_falla": float(prob[y == 1].mean()), "prob_media_falla_ultimo_tercio": float(prob[-n // 3:].mean()),
    "primera_alarma": primera, "retraso_alarma": None if primera is None else primera - ini,
    "alarmas_antes_de_la_falla": int(alarma[:ini].sum()),
    "probabilidades": [round(float(x), 4) for x in prob],
}
ua = 0.65
yh2 = prob >= ua
al2 = persistencia(yh2)
res["umbral_alt"] = {"umbral": ua, "fp": int(((y == 0) & yh2).sum()), "fn": int(((y == 1) & ~yh2).sum()),
                     "primera_alarma": int(np.argmax(al2)) if al2.any() else None, "retraso": (int(np.argmax(al2)) - ini) if al2.any() else None}
fn_, pn = None, None
if a.normal:
    fn_, pn = analizar(a.normal)
    sobre = pn >= u
    yt, pt = np.concatenate([y, np.zeros(len(pn), int)]), np.concatenate([prob, pn])
    yht = (pt >= u).astype(int)
    res["normal"] = {
        "video": Path(a.normal).name, "fotogramas": len(pn), "ancho": fn_[0].shape[1], "alto": fn_[0].shape[0],
        "fp": int(sobre.sum()), "alarmas": int(persistencia(sobre).sum()),
        "prob_media": float(pn.mean()), "prob_max": float(pn.max()),
        "probabilidades": [round(float(x), 4) for x in pn],
    }
    res["conjunto"] = {
        "fotogramas": len(yt), "normales": int((yt == 0).sum()), "con_falla": int(yt.sum()),
        "fp": int(((yt == 0) & (yht == 1)).sum()), "vn": int(((yt == 0) & (yht == 0)).sum()),
        "precision": float(precision_score(yt, yht)), "recall": float(recall_score(yt, yht)), "f1": float(f1_score(yt, yht)),
        "exactitud": float((yt == yht).mean()), "roc_auc": float(roc_auc_score(yt, pt)),
    }
json.dump(res, open(RAIZ / "model" / "prueba_video.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# Figura: fotogramas de muestra y probabilidad a lo largo del video
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555", "savefig.dpi": 200, "savefig.bbox": "tight"})
C_OK, C_FAIL, C_GREY = "#4C72B0", "#C44E52", "#9A9A9A"
sel = np.unique(np.concatenate([np.linspace(0, ini - 2, 2).astype(int), [ini + 4], np.linspace(ini + 30, n - 1, 3).astype(int)]))
filas = 4 if pn is not None else 2
fig = plt.figure(figsize=(11, 5.6 if filas == 2 else 9.6))
gs = fig.add_gridspec(filas, len(sel), height_ratios=[1, 1.55, 1, 1.1][:filas], hspace=0.34, wspace=0.04)
for k, i in enumerate(sel):
    ax = fig.add_subplot(gs[0, k]); ax.imshow(frames[i]); ax.axis("off")
    ax.set_title(f"fotograma {i} · P = {prob[i]:.2f}".replace(".", ","), fontsize=8, color=C_FAIL if prob[i] >= u else "#333")
ax = fig.add_subplot(gs[1, :])
ax.axvspan(ini, n - 1, color=C_FAIL, alpha=0.07, lw=0)
ax.plot(np.arange(n), prob, color="black", lw=1.4)
ax.axhline(u, color=C_GREY, ls="--", lw=1)
ax.text(n - 1, u + 0.02, f"umbral = {u:.2f}".replace(".", ","), color="#555", ha="right")
ax.text(ini / 2, 1.03, "impresión normal", color=C_OK, ha="center", fontweight="bold")
ax.text((ini + n) / 2, 1.03, "falla visible (espagueti)", color=C_FAIL, ha="center", fontweight="bold")
ax.axvline(ini, color=C_FAIL, lw=1)
if primera is not None:
    ax.plot([primera], [prob[primera]], "o", color=C_FAIL, ms=6)
    ax.annotate(f"{'alarma prematura' if primera < ini else 'alarma'} (fotograma {primera})", (primera, prob[primera]), xytext=(18, -34), textcoords="offset points", color=C_FAIL, arrowprops=dict(arrowstyle="-", color=C_FAIL, lw=0.8))
ax.set_xlim(0, n - 1); ax.set_ylim(0, 1.1); ax.set_xlabel("Fotograma del timelapse"); ax.set_ylabel("Probabilidad de falla")
if pn is not None:
    m = len(pn)
    for k, i in enumerate(np.linspace(0, m - 1, len(sel)).astype(int)):
        ax = fig.add_subplot(gs[2, k]); ax.imshow(fn_[i]); ax.axis("off")
        ax.set_title(f"fotograma {i} · P = {pn[i]:.2f}".replace(".", ","), fontsize=8, color="#333")
    ax = fig.add_subplot(gs[3, :])
    ax.plot(np.arange(m), pn, color="black", lw=1.4)
    ax.axhline(u, color=C_GREY, ls="--", lw=1)
    ax.text(m - 1, u + 0.03, f"umbral = {u:.2f}".replace(".", ","), color="#555", ha="right")
    ax.text(m / 2, 1.03, "impresión normal completa (segundo video)", color=C_OK, ha="center", fontweight="bold")
    ax.set_xlim(0, m - 1); ax.set_ylim(0, 1.1); ax.set_xlabel("Fotograma del timelapse"); ax.set_ylabel("Probabilidad de falla")
(RAIZ / "reports" / "figures").mkdir(parents=True, exist_ok=True)
fig.savefig(RAIZ / "reports" / "figures" / "fig19_prueba_video.png")
print({k: v for k, v in res.items() if k not in ("probabilidades", "normal")}, {k: v for k, v in res.get("normal", {}).items() if k != "probabilidades"})
