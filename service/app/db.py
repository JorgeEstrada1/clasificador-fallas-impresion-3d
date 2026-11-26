"""Persistencia del historial de predicciones en SQLite y de las miniaturas en disco."""
import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

SERVICIO = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.getenv("DB_PATH", SERVICIO / "predicciones.db"))
CAPTURAS = Path(os.getenv("CAPTURAS_DIR", SERVICIO / "capturas"))


def conectar():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init():
    CAPTURAS.mkdir(parents=True, exist_ok=True)
    with conectar() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS predicciones (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fecha TEXT NOT NULL,
            impresora TEXT,
            origen TEXT,
            archivo TEXT,
            miniatura TEXT,
            probabilidad REAL, prediccion INTEGER, nivel TEXT,
            brillo REAL, nitidez REAL, avisos TEXT,
            falla_real INTEGER)""")


def guardar(img, salida: dict, impresora=None, origen="foto", archivo=None, falla_real=None) -> int:
    with conectar() as con:
        cur = con.execute(
            """INSERT INTO predicciones (fecha, impresora, origen, archivo, probabilidad, prediccion, nivel,
               brillo, nitidez, avisos, falla_real) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (datetime.now().isoformat(timespec="seconds"), impresora, origen, archivo, salida["probabilidad_falla"],
             salida["prediccion"], salida["nivel_riesgo"], salida["calidad"]["brillo"], salida["calidad"]["nitidez"],
             json.dumps(salida["calidad"]["avisos"], ensure_ascii=False), falla_real))
        pid = cur.lastrowid
        mini = img.copy()
        mini.thumbnail((320, 320))
        nombre = f"{pid:06d}.jpg"
        mini.save(CAPTURAS / nombre, quality=80)
        con.execute("UPDATE predicciones SET miniatura=? WHERE id=?", (nombre, pid))
    return pid


def listar(limite: int = 200):
    with conectar() as con:
        filas = con.execute("SELECT * FROM predicciones ORDER BY id DESC LIMIT ?", (limite,)).fetchall()
    out = []
    for f in filas:
        d = dict(f)
        d["avisos"] = json.loads(d["avisos"] or "[]")
        out.append(d)
    return out


def estadisticas():
    with conectar() as con:
        r = con.execute("""SELECT COUNT(*) total, COALESCE(SUM(prediccion),0) alertas,
                           COALESCE(AVG(probabilidad),0) prob_media,
                           COALESCE(SUM(nivel='ALTO'),0) alto, COALESCE(SUM(nivel='MEDIO'),0) medio,
                           COALESCE(SUM(nivel='BAJO'),0) bajo FROM predicciones""").fetchone()
        rv = con.execute("""SELECT COUNT(*) n, COALESCE(SUM(prediccion=falla_real),0) aciertos
                            FROM predicciones WHERE falla_real IS NOT NULL""").fetchone()
    d = dict(r)
    d.update(con_etiqueta=rv["n"], aciertos=rv["aciertos"],
             exactitud_en_vivo=round(rv["aciertos"] / rv["n"], 4) if rv["n"] else None)
    return d


def borrar():
    with conectar() as con:
        con.execute("DELETE FROM predicciones")
    for f in CAPTURAS.glob("*.jpg"):
        f.unlink()
