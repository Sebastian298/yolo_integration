# Mapeo: Asignacion vs Codigo del Proyecto

Este documento relaciona cada punto de la asignacion con los archivos y componentes del codigo que lo implementan.

---

## Sistema de Deteccion de Objetos en Video en Tiempo Real

Crear un sistema que detecte objetos en video en tiempo real usando la camara web.

---

## 1. Implementacion YOLO

| Requisito de la asignacion | Implementacion en el codigo |
|---------------------------|-----------------------------|
| Configurar **YOLO** para deteccion en tiempo real | `src/detector.py`: Clase `ObjectDetector` carga el modelo `yolov8n.pt` en el constructor. Metodo `detect(frame)` ejecuta inferencia por frame. |
| Optimizar el sistema para **rendimiento en video** | `src/detector.py`: Uso de YOLOv8n (modelo nano, mas rapido). `src/video_stream.py`: Pipeline secuencial captura-deteccion-anotacion-streaming sin buffers innecesarios. `src/metrics.py`: Calculo de FPS en ventana deslizante de 2 segundos. |
| Manejar **multiples objetos simultaneamente** | `src/detector.py`: El metodo `detect()` retorna una lista de `Detection`; YOLO detecta todos los objetos en un frame de forma nativa. `ObjectDetector.draw_detections()` dibuja todas las cajas en el frame. |

**Archivos clave:** `src/detector.py`, `src/video_stream.py`

---

## 2. Interfaz de Usuario

| Requisito de la asignacion | Implementacion en el codigo |
|---------------------------|-----------------------------|
| Desarrollar una **interfaz para visualizacion** | `templates/index.html`: Pagina principal con video en vivo. `static/css/style.css`: Estilos (dark theme, layout responsivo). `app.py`: Ruta `/` y `/video_feed` sirven la interfaz y el stream MJPEG. |
| Mostrar **metricas en tiempo real** | `static/js/app.js`: `fetchMetrics()` llama a `/api/metrics` cada segundo y actualiza FPS, frames, detecciones, precision, recall, F1, TP/FP/FN y desglose por clase. `src/metrics.py`: `MetricsTracker.to_dict()` expone las metricas. `app.py`: Ruta `/api/metrics`. |
| Implementar **grabacion de resultados** | `src/recorder.py`: Clase `VideoRecorder` con `start()`, `write_frame()`, `stop()`. Guarda MP4 en `recordings/`. `src/video_stream.py`: Llama a `recorder.write_frame(annotated)` en cada frame. `app.py`: Rutas `/api/record/start` y `/api/record/stop`. `static/js/app.js`: Boton "Start/Stop Recording" que invoca estas rutas. |

**Archivos clave:** `templates/index.html`, `static/css/style.css`, `static/js/app.js`, `src/recorder.py`, `app.py`

---

## 3. Analisis de Resultados

| Requisito de la asignacion | Implementacion en el codigo |
|---------------------------|-----------------------------|
| Calcular **precision** y **recall** | `src/metrics.py`: `SessionMetrics.precision` (TP / (TP + FP)) y `SessionMetrics.recall` (TP / (TP + FN)). `MetricsTracker.update()` clasifica detecciones: confianza >= 0.65 = TP, < 0.65 = FP; caida de conteo entre frames = FN. |
| Analizar **falsos positivos** y **falsos negativos** | `src/metrics.py`: `SessionMetrics` tiene `true_positives`, `false_positives`, `false_negatives`. Contadores actualizados en `MetricsTracker.update()`. Expuestos en la UI via `/api/metrics`. |
| Generar **reportes de desempeno** | `src/report.py`: Clase `ReportGenerator` con `generate_json()` y `generate_csv()`. Incluye resumen de sesion, per-class stats, timeline. `app.py`: Rutas `/api/report` y `/api/report/csv`. Guardan en `reports/`. |

**Archivos clave:** `src/metrics.py`, `src/report.py`, `app.py`

---

## Resumen por Archivo

| Archivo | Puntos de la asignacion |
|---------|-------------------------|
| `src/detector.py` | 1 (YOLO, rendimiento, multiples objetos) |
| `src/video_stream.py` | 1, 2 (pipeline YOLO, grabacion) |
| `src/metrics.py` | 3 (precision, recall, FP, FN) |
| `src/recorder.py` | 2 (grabacion) |
| `src/report.py` | 3 (reportes) |
| `app.py` | 2, 3 (rutas, API) |
| `templates/index.html` | 2 (interfaz) |
| `static/css/style.css` | 2 (interfaz) |
| `static/js/app.js` | 2 (metricas en vivo, controles) |
