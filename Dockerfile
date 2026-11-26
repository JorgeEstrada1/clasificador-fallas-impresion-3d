FROM python:3.12-slim
WORKDIR /app
COPY service/requirements.txt service/requirements.txt
RUN pip install --no-cache-dir -r service/requirements.txt
COPY model/mobilenetv3_fallas3d.onnx model/metricas_modelo.json model/
COPY model/ejemplos/ model/ejemplos/
COPY service/ service/
WORKDIR /app/service
ENV MODEL_DIR=/app/model
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
