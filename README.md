# YOLO Real-Time Object Detection System

Sistema de deteccion de objetos en video en tiempo real usando la camara web, YOLO (Ultralytics) y Flask.

## Requisitos

- Python 3.10+
- Webcam
- Entorno virtual (recomendado)

## Instalacion

```bash
# Crear y activar entorno virtual (Windows)
python -m venv .venv
.venv\Scripts\activate

# Instalar dependencias
pip install -r requirements.txt
```

## Uso

```bash
python app.py
```

Abrir el navegador en `http://localhost:5000`. La webcam se activa automaticamente y muestra detecciones en vivo con metricas en tiempo real.

## Caracteristicas

- **Deteccion en tiempo real**: YOLOv8n para inferencia rapida
- **Interfaz web**: Dashboard con video en vivo, metricas y controles
- **Metricas**: FPS, precision, recall, F1, TP/FP/FN, desglose por clase
- **Grabacion**: Guarda video con detecciones en `recordings/`
- **Reportes**: Exporta JSON y CSV con estadisticas de sesion en `reports/`

## Estructura del Proyecto

```
yolo_integration/
├── app.py              # Punto de entrada Flask
├── requirements.txt
├── src/
│   ├── detector.py     # Wrapper YOLO
│   ├── video_stream.py # Captura y streaming MJPEG
│   ├── metrics.py      # Precision, recall, FP/FN
│   ├── recorder.py     # Grabacion de video
│   └── report.py       # Generacion de reportes
├── static/             # CSS y JavaScript
├── templates/          # HTML
├── tests/              # Pruebas unitarias
└── docs/               # Documentacion
```

## Documentacion

- [docs/assignment_map.md](docs/assignment_map.md) - Relacion entre puntos de la asignacion y el codigo
- [docs/source_code.md](docs/source_code.md) - Codigo fuente integrado por carpetas
- [docs/feature/yolo_detection_system.md](docs/feature/yolo_detection_system.md) - Arquitectura y flujo de datos

## Tests

```bash
pytest tests/ -v
```

## Licencia

Proyecto academico.
