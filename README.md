# CCTV Suspicious Behavior MVP (Python)

MVP de deteccion de intrusiones/conducta sospechosa en CCTV usando:
- YOLO preentrenado (configs listas para `yolo26m.pt` y `yolo26l.pt`)
- Tracking por ByteTrack (`bytetrack.yaml`)
- Reglas por `track_id` para:
  - `loitering`
  - `vehicle_stopped`
  - `line_crossing` (hacia adentro)
  - `gate_open_too_long` (puerta abierta por demasiado tiempo)
  - `fence_proximity` y `fence_impact` (muy cerca/posible choque con la reja)

## Requisitos

```bash
pip install ultralytics opencv-python numpy pyyaml requests
```

O directo desde archivo:

```bash
python3 -m pip install -r "/Users/lbpbp/Documents/New project/requirements.txt"
```

## Configuracion

Edita `/Users/lbpbp/Documents/New project/config.yaml`:
- `zones.gate_zone.polygon`: coordenadas del porton/reja
- `lines.entry_line`: linea virtual + `inside_point`
- `rules.*`: thresholds (segundos, movimiento, cooldown)
- `rules.line_crossing.direction`: `inward`, `outward` o `both`
- `rules.line_crossing.classes`: por ejemplo `["person", "bicycle"]`
- `rules.gate_open_too_long.roi`: ROI de la puerta en formato `[x1, y1, x2, y2]`
- `rules.fence_perimeter`: segmentos de reja + distancia por clase + impacto
- `rules.night_hours`: ventana de alerta (ejemplo 22:00-06:00)
- `alerting.telegram` o `alerting.email`
- `model.shape_filters`: filtros por tamano/aspecto para reducir falsos positivos (arbol/reja)
- `identity`: seguimiento de persona por apariencia (ID `P1/P2` + tag simple de ropa)
- `camera_profiles`: overrides por camara/video (ej: reja a izquierda vs derecha)

Nota: si no pasas `--config`, el script busca `config.yaml` primero en tu `cwd` y si no existe ahi, usa automaticamente el `config.yaml` junto a `main.py`.
Si `camera_profiles` tiene un match para el `--source`, se aplican esos overrides automaticamente antes de iniciar el pipeline.

## Ejecucion

```bash
python main.py --source video.mp4
```

Prueba corta (recomendada al inicio):

```bash
python3 "/Users/lbpbp/Documents/New project/main.py" --source "/ruta/real/video.mp4" --max-frames 300
```

Para escena de robo de bici en este repo:

```bash
# Mas precision (mas lento)
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 "/Users/lbpbp/Documents/New project/main.py" --source "/Users/lbpbp/security-mvp/data/video.mp4" --config "/Users/lbpbp/Documents/New project/config_bike.yaml" --show

# Mas fluido para preview en vivo
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 "/Users/lbpbp/Documents/New project/main.py" --source "/Users/lbpbp/security-mvp/data/video.mp4" --config "/Users/lbpbp/Documents/New project/config_bike_fast.yaml" --show

# Escena nocturna (preprocesado low-light)
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 "/Users/lbpbp/Documents/New project/main.py" --source "/Users/lbpbp/Downloads/VIDEO-2026-02-07-19-18-12.mp4" --config "/Users/lbpbp/Documents/New project/config_night_company.yaml" --show

# Escena nocturna estacionamiento/empresa (config afinada para tus videos 19-15/19-16/19-18)
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 "/Users/lbpbp/Documents/New project/main.py" --source "/Users/lbpbp/Downloads/VIDEO-2026-02-07-19-18-12.mp4" --config "/Users/lbpbp/Documents/New project/config_night_parking.yaml" --show

# Escena nocturna agresiva (max recall, mas lento en CPU)
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 "/Users/lbpbp/Documents/New project/main.py" --source "/Users/lbpbp/Downloads/VIDEO-2026-02-07-19-18-12.mp4" --config "/Users/lbpbp/Documents/New project/config_night_parking_aggressive.yaml" --show

# Escena nocturna con YOLO26 (prioriza deteccion de persona en baja luz)
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 "/Users/lbpbp/Documents/New project/main.py" --source "/Users/lbpbp/Downloads/VIDEO-2026-02-07-19-18-12.mp4" --config "/Users/lbpbp/Documents/New project/config_night_parking_yolo26.yaml" --show

# Escena nocturna con YOLO26m (equilibrio precision/velocidad)
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 "/Users/lbpbp/Documents/New project/main.py" --source "/Users/lbpbp/Downloads/VIDEO-2026-02-07-19-18-12.mp4" --config "/Users/lbpbp/Documents/New project/config_night_parking_yolo26m.yaml" --show

# Escena nocturna con YOLO26l (mas recall para persona/perro en baja luz)
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 "/Users/lbpbp/Documents/New project/main.py" --source "/Users/lbpbp/Downloads/VIDEO-2026-02-07-19-18-12.mp4" --config "/Users/lbpbp/Documents/New project/config_night_parking_yolo26l.yaml" --show

# Escena nocturna realtime (fluida, para monitoreo en vivo)
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 "/Users/lbpbp/Documents/New project/main.py" --source "/Users/lbpbp/Downloads/VIDEO-2026-02-07-19-18-12.mp4" --config "/Users/lbpbp/Documents/New project/config_night_realtime.yaml" --show
```

Notas:
- En la primera ejecucion puede descargar el peso del modelo configurado (`yolo26m.pt` o `yolo26l.pt`).

Con preview en pantalla:

```bash
python main.py --source video.mp4 --show
```

Controles en la ventana:
- `espacio`: pausa/reanuda
- `p`: pausa/reanuda (alternativa)
- `n`: avanzar un frame (solo en pausa)
- `b`: retroceder un frame dentro del buffer mostrado (solo en pausa)
- `f`: activar/desactivar camara rapida (x3 por defecto, configurable)
- Boton `FAST` (arriba a la derecha): hace lo mismo que `f`
- Boton `PAUSE` (arriba a la derecha): pausa/reanuda con click
- `r`: activar/desactivar realtime-lock (en MP4/local)
- `q`: salir
- Barra inferior (timeline): puedes arrastrarla para saltar a un momento especifico (en MP4/local).

Opciones utiles:
- `--display-fps 0`: usa FPS del video (normal). Puedes fijar otro valor si quieres.
- `--disable-pose`: desactiva postura para que la vista vaya mas fluida.
- `--realtime-lock`: activa salto de frames para mantener velocidad visual real (por defecto viene apagado).
- `--no-realtime-lock`: fuerza desactivar realtime-lock.
- `ui.normal_mode.detector_stride` (config): ejecuta deteccion cada N frames (sube fluidez).
- `ui.realtime_lock.max_skip_frames` (config): limita cuanto puede saltar por iteracion (recomendado 6-12).
- `ui.realtime_lock.skip_tolerance_frames` (config): atraso permitido antes de saltar frames (subirlo evita acelerones).

Armas:
- COCO no detecta armas de forma confiable.
- Para `weapon_detected`, activa `weapons.enabled: true` y usa `weapons.weights` con un modelo custom entrenado para `gun/knife`.

Nube/n8n:
- No se envia stream completo por defecto.
- El detector corre local (o en servidor edge) leyendo RTSP/MP4.
- Solo cuando hay evento se envia payload JSON + snapshot/clip a webhook de n8n.

Acciones violentas:
- YOLO detector por si solo no entiende acciones complejas.
- En este MVP se aproxima con pose y reglas: `posture_aggressive_gesture`, `posture_crouching`, `posture_looking_around`.
- Para mayor precision en violencia real, la siguiente fase ideal es un modelo de accion (video transformer) + calibracion por camara.

RTSP (opcional/experimental en este MVP):

```bash
python main.py --source rtsp://usuario:password@ip:puerto/stream
```

## Salidas

- Eventos JSON: `/Users/lbpbp/Documents/New project/outputs/events/*.json`
- Log CSV: `/Users/lbpbp/Documents/New project/outputs/events/events.csv`
- Snapshots: `/Users/lbpbp/Documents/New project/outputs/snapshots/*.jpg`
- Clips: `/Users/lbpbp/Documents/New project/outputs/clips/*.mp4`

## Resumen en consola

Cada evento imprime una linea en tiempo real, por ejemplo:

```text
[22:14:08] EVENT=loitering track_id=7 class=person score=0.88 totals={'loitering': 1} total=1
```

## Ajuste de precision

En `config.yaml` o `config_bike.yaml` puedes mejorar deteccion dificil (reja/objetos pequenos):
- `model.imgsz`: subir a `960` o `1280`
- `model.conf`: bajar (mas recall) o subir (menos falsos)
- `model.target_classes`: incluir `"bicycle"` si te interesa robo de bicicleta
