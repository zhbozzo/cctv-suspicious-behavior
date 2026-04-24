# Contexto completo — CCTV Suspicious Behavior MVP

## Qué es este proyecto

Sistema de detección de comportamiento sospechoso en cámaras de seguridad (CCTV). Corre **100% local** (Mac/Edge server), lee video desde archivo MP4 o stream RTSP, aplica detección YOLO + tracking por ByteTrack, evalúa reglas de comportamiento frame a frame, y cuando hay un evento dispara una alerta (Telegram / Email) + guarda snapshot JPG + clip MP4.

No hay backend web ni base de datos. Todo el output es archivos locales + webhooks opcionales.

---

## Lenguaje y versión

- **Python 3.13** (ruta en Mac: `/Library/Frameworks/Python.framework/Versions/3.13/bin/python3`)
- Sin virtualenv configurado; dependencias instaladas globalmente en esa versión.

---

## Ubicación del proyecto

```
/Users/lbpbp/Documents/New project/
```

---

## Archivos clave

| Archivo | Rol |
|---|---|
| `main.py` | Pipeline principal: carga modelo, loop de frames, reglas, UI, outputs |
| `alerting.py` | Dispatcher de alertas (Telegram bot + SMTP email) |
| `clip_buffer.py` | Buffer circular de frames para clips pre/post evento |
| `geometry.py` | Funciones geométricas puras (polígono, cruce de línea, distancia bbox↔segmento) |
| `config.yaml` | Config base/genérica |
| `config_bike.yaml` | Config afinada para robo de bicicleta (imgsz 960, umbral 0.15) |
| `config_bike_fast.yaml` | Igual pero prioriza fluidez (stride alto) |
| `config_night_company.yaml` | Escena nocturna empresa |
| `config_night_parking.yaml` | Escena nocturna estacionamiento |
| `config_night_parking_yolo26m.yaml` | Igual + YOLO26m, preprocesado CLAHE+gamma |
| `config_night_parking_yolo26l.yaml` | Igual pero modelo más grande (más recall) |
| `config_night_parking_yolo26x.yaml` | Modelo extra-large |
| `config_night_parking_aggressive.yaml` | Max recall (más lento, más falsos positivos) |
| `config_night_realtime.yaml` | Optimizado para monitoreo en vivo (fluido) |
| `bytetrack_night.yaml` | Parámetros ByteTrack afinados para baja luz |
| `requirements.txt` | Dependencias pip |
| `TRAIN_DOG_NIGHT.md` | Guía para fine-tuning YOLO26 con datos nocturnos propios |
| `training/dog_night_data_template.yaml` | Template de dataset YOLO para entrenamiento |

---

## Modelos de detección (pesos locales en el proyecto)

### Modelos YOLO26 (generación más nueva — los principales)
| Archivo | Tamaño | Uso |
|---|---|---|
| `yolo26m.pt` | Medium | Balance velocidad/precisión — config por defecto |
| `yolo26l.pt` | Large | Más recall en baja luz (persona/perro) |
| `yolo26x.pt` | Extra-large | Máxima precisión, más lento |

### Modelos YOLOv8 (legacy / auxiliares)
| Archivo | Uso |
|---|---|
| `yolov8n.pt` | Nano — rápido, baja precisión |
| `yolov8s.pt` | Small |
| `yolov8m.pt` | Medium |
| `yolov8l.pt` | Large |
| `yolov8n-pose.pt` | Pose estimation (keypoints 17 puntos COCO) |

> También hay copias de algunos pesos en `~/` (home del usuario) como `~/yolo26m.pt`, `~/yolov8n.pt`, etc. El proyecto usa los que están dentro de la carpeta del proyecto o los resuelve por ruta relativa al config.

### Tracker
- **ByteTrack** (`bytetrack.yaml` / `bytetrack_night.yaml`)
- Requiere dependencia `lapx` para la asignación húngara

---

## Dependencias (`requirements.txt`)

```
ultralytics     # YOLO inference + ByteTrack integrado
opencv-python   # cv2: lectura de video, preprocesado, draw, VideoWriter
numpy           # operaciones de array
pyyaml          # carga de configs
requests        # llamadas a la API de Telegram
lapx            # asignación húngara para ByteTrack/BotSORT
```

Instalación:
```bash
python3 -m pip install -r "/Users/lbpbp/Documents/New project/requirements.txt"
```

---

## Arquitectura del pipeline (`main.py`)

```
Video (MP4 / RTSP)
        │
        ▼
Preprocesado de frame (opcional)
  - CLAHE en canal L (espacio LAB) — mejora baja luz
  - Corrección gamma
  - Denoise bilateral (opcional)
        │
        ▼
YOLO detect+track (ultralytics model.track())
  - conf, iou, imgsz configurables por YAML
  - class_conf_overrides: confianza mínima por clase (ej: person=0.03 para baja luz)
  - target_classes: filtra solo las clases de interés
        │
        ▼
Por cada track_id → TrackState (dataclass)
  - Historial de posiciones (deque)
  - Tiempo en zona, alertas enviadas, etc.
  - Apariencia: clothing_tag, appearance_signature (embedding de color)
        │
        ▼
Evaluación de reglas (frame por frame):
  1. loitering
  2. vehicle_stopped
  3. line_crossing
  4. gate_open_too_long (frame diff vs baseline)
  5. fence_proximity / fence_impact
  6. posture (crouch / looking_around / aggressive_gesture) — requiere pose model
  7. weapons (deshabilitado — necesita modelo custom)
  8. night_hours (filtro de ventana horaria)
        │
        ▼
Evento detectado →
  - EventStore: JSON por evento + CSV acumulativo
  - Snapshot JPG
  - ClipBuffer: clip MP4 (pre_event_seconds + post_event_seconds)
  - AlertDispatcher: Telegram sendPhoto o SMTP email
        │
        ▼
UI OpenCV (si --show):
  - Bounding boxes, labels, track_id
  - Polígono de zona, línea de cruce virtual, segmentos de reja
  - Timeline arrastrable (MP4)
  - Controles: espacio/p=pausa, n=next frame, b=back, f=fast mode, r=realtime-lock, q=salir
  - Botones FAST / PAUSE en overlay
```

---

## Dataclasses principales

### `TrackState`
Estado por track_id activo. Contiene:
- `class_name`, `zone_points` (historial de posiciones)
- `zone_enter_time`, `loiter_alerted`, `vehicle_alerted`
- `last_centroid`, `last_cross_time`, `last_seen_frame`
- Pose: `crouch_start_time`, `head_turn_history`, `wrist_speed_history`
- Apariencia: `person_uid`, `clothing_tag`, `appearance_signature`
- Reja: `fence_near_start_time`, `fence_impact_hits`

### `GateOpenState`
Estado de la puerta (frame diff vs baseline flotante). Acumula baseline en los primeros N frames y luego compara diferencia media de píxeles.

### `FenceMotionState`
Estado de movimiento en la reja (baseline + ratio de píxeles con movimiento).

### `PoseDetection`
Box + score + keypoints_xy (17 puntos) + keypoints_conf — output del modelo pose, emparejado a track_id por IoU.

### `ClipBuffer`
Buffer circular de `pre_frames` frames. Al detectar evento: toma los frames acumulados + sigue grabando `post_frames` más → escribe MP4 con `cv2.VideoWriter`.

---

## Sistema de configuración (YAML)

Secciones principales:

```yaml
model:
  weights: yolo26m.pt          # ruta relativa al script o absoluta
  tracker: bytetrack.yaml
  conf: 0.35                   # confianza global
  iou: 0.45
  imgsz: 640                   # 640 / 960 / 1280
  target_classes: [person, car, truck, motorcycle, dog]
  class_conf_overrides:        # override de conf por clase (baja luz usa 0.01-0.03)
    person: 0.03
    dog: 0.015

pose:
  enabled: false               # activa modelo de pose separado
  weights: yolov8n-pose.pt
  run_every_n_frames: 2        # solo corre cada N frames (performance)

preproc:
  enabled: true
  low_light:
    enabled: true
    clahe_clip: 4.0            # más alto = más contraste
    clahe_tile: 8
    gamma: 2.1                 # >1 = imagen más brillante
  denoise:
    enabled: false
    diameter: 5
    sigma_color: 45
    sigma_space: 45

weapons:
  enabled: false               # necesita modelo custom (no incluido)

ui:
  normal_mode:
    detector_stride: 6         # corre YOLO cada 6 frames (fluidez)
  fast_mode:
    detector_stride: 8
    speed_multiplier: 3.0
  realtime_lock:
    max_skip_frames: 10

video:
  pre_event_seconds: 10        # segundos antes del evento en el clip
  post_event_seconds: 10

paths:
  events_dir: outputs/events
  clips_dir: outputs/clips
  snapshots_dir: outputs/snapshots

zones:
  gate_zone:
    polygon: [[x1,y1],[x2,y2],...]   # coordenadas en píxeles del frame

lines:
  entry_line:
    p1: [x, y]
    p2: [x, y]
    inside_point: [x, y]       # punto de referencia que define "adentro"

rules:
  loitering:
    enabled: true
    seconds: 60                # tiempo en zona para disparar alerta
  vehicle_stopped:
    enabled: true
    seconds: 45
    motion_threshold_px_per_frame: 2.0
  line_crossing:
    enabled: true
    direction: inward           # inward | outward | both
    classes: [person, bicycle]
    pair_person_bicycle: true   # detecta bici+persona cruzando juntos
    cooldown_seconds: 5
  gate_open_too_long:
    enabled: false
    roi: [x1, y1, x2, y2]     # ROI de la puerta en píxeles
    baseline_frames: 30
    diff_threshold: 25.0       # diferencia media de píxeles para "abierta"
    min_open_seconds: 2.0
  posture:
    enabled: false
    crouch:
      enabled: true
      crouch_ratio_threshold: 0.85
      min_seconds: 2.0
    looking_around:
      enabled: true
      window_seconds: 3.0
      min_sign_changes: 2
    aggressive_gesture:
      enabled: false
  night_hours:
    enabled: true
    start: '22:00'
    end: '06:00'

tracking:
  max_missing_seconds: 5       # mantiene track_id N segundos sin detección

alerting:
  telegram:
    enabled: false
    bot_token: ''
    chat_id: ''
    send_photo: true
  email:
    enabled: false
    smtp_host: ''
    smtp_port: 587
    username: ''
    password: ''
    to_email: ''
    use_tls: true

# Opcional: perfiles por cámara
camera_profiles:
  - name: "camara-entrada"
    source_contains: ["VIDEO-2026-02-07-19-15"]
    overrides:
      lines:
        entry_line:
          p1: [100, 50]
          p2: [100, 460]
          inside_point: [200, 250]
```

El sistema hace **deep merge**: los `overrides` en `camera_profiles` se fusionan encima de la config base, solo sobreescriben lo que especifican.

---

## Reglas de detección — detalle

### 1. `loitering`
Persona/objeto dentro del `gate_zone` polygon por más de `seconds` segundos seguidos. Usa `zone_enter_time` y reinicia si el objeto sale de la zona.

### 2. `vehicle_stopped`
Vehículo (`car`, `truck`) con movimiento promedio < `motion_threshold_px_per_frame` durante `history_seconds`. Mide desplazamiento de centroide entre frames con la función `average_motion()` de `geometry.py`.

### 3. `line_crossing`
Línea virtual definida por `p1`, `p2`, `inside_point`. La función `crossing_direction()` en `geometry.py` determina si el centroide cruzó de un lado al otro (usando producto vectorial → signo). Modos: `inward`, `outward`, `both`. Si `pair_person_bicycle: true`, agrupa persona+bici que crucen juntos en `pair_window_seconds` a menos de `pair_max_distance_px`.

### 4. `gate_open_too_long`
Frame difference: compara el ROI actual vs un baseline flotante (`cv2.accumulateWeighted`). Si la diferencia media de píxeles (after Gaussian blur) supera `diff_threshold` por `min_open_seconds`, dispara alerta. El baseline se actualiza lentamente con `baseline_update_alpha` cuando la puerta está cerrada.

### 5. `fence_proximity` / `fence_impact`
La reja se define como segmentos de polígono. `bbox_to_polyline_distance()` en `geometry.py` mide distancia del bounding box a cada segmento de reja. Si < `proximity_distance_px` → `fence_proximity`. Si hay múltiples hits en corto tiempo → `fence_impact` (posible golpe a la reja).

### 6. `posture` (requiere pose model)
El modelo pose (`yolov8n-pose.pt`) corre cada `run_every_n_frames` y se empareja a tracks por IoU. Keypoints COCO 17 puntos:
- **crouch**: ratio muslo/torso > threshold (hombros, caderas, rodillas)
- **looking_around**: movimiento lateral de nariz relativo a hombros (head_turn) con N cambios de signo en ventana de tiempo
- **aggressive_gesture**: velocidad de muñecas > threshold mientras el cuerpo se mueve lento

### 7. `night_hours`
Filtro opcional: solo dispara alertas en la ventana horaria configurada (maneja medianoche: ej. 22:00-06:00).

---

## Salidas generadas

```
outputs/
  events/
    events.csv                    # CSV acumulativo de todos los eventos
    {event_id}.json               # JSON por evento con todos los campos
  snapshots/
    {event_id}.jpg
  clips/
    {event_id}.mp4                # pre_event + post_event segundos
```

Ejemplo de evento JSON:
```json
{
  "event_id": "20260208_210537_646043_fence_motion_activity_t-1",
  "timestamp": "2026-02-08T21:05:37.646043",
  "event_type": "fence_motion_activity",
  "track_id": -1,
  "class_name": "",
  "score": 0.0,
  "source": "VIDEO-2026-02-07-19-18-12.mp4",
  "human_summary": "...",
  "snapshot_path": "outputs/snapshots/....jpg",
  "clip_path": "outputs/clips/....mp4",
  "details": {}
}
```

---

## Cómo se ejecuta

```bash
# Básico
python3 main.py --source video.mp4

# Con config específica y preview visual
python3 main.py --source video.mp4 --config config_bike.yaml --show

# Solo primeros N frames (prueba rápida)
python3 main.py --source video.mp4 --max-frames 300

# Escena nocturna
python3 main.py \
  --source "/ruta/al/VIDEO-2026-02-07-19-18-12.mp4" \
  --config config_night_parking_yolo26m.yaml \
  --show

# Stream RTSP
python3 main.py --source rtsp://user:pass@192.168.1.100:554/stream
```

Flags disponibles:
- `--source` (requerido): MP4, MOV, MKV, AVI o RTSP URL
- `--config`: ruta al YAML (por defecto busca `config.yaml` en cwd, luego junto a `main.py`)
- `--show`: activa preview OpenCV
- `--max-frames N`: procesa solo N frames
- `--display-fps N`: FPS del preview (0 = usa FPS del video)
- `--disable-pose`: fuerza desactivar pose aunque config lo tenga activo
- `--realtime-lock`: salta frames para mantener velocidad real (útil en RTSP)
- `--no-realtime-lock`: fuerza desactivar

---

## Video de datos de prueba

- `/Users/lbpbp/security-mvp/data/video.mp4` — escena robo de bicicleta
- `/Users/lbpbp/Downloads/VIDEO-2026-02-07-19-15-*.mp4` — escenas nocturnas empresa/estacionamiento

---

## Alertas (alerting.py)

**Telegram**: llama a `https://api.telegram.org/bot{token}/sendPhoto` con el snapshot adjunto. Si el snapshot no existe, usa `sendMessage`. Requiere `bot_token` y `chat_id` en config.

**Email (SMTP)**: usa `smtplib.SMTP` con STARTTLS. Adjunta el snapshot JPG como `image/jpeg`. Requiere `smtp_host`, `to_email` en config.

Ambos pueden coexistir. Los errores se capturan y retornan como lista de strings (no crashean el pipeline).

---

## Fine-tuning (TRAIN_DOG_NIGHT.md)

Para entrenar YOLO26 con datos propios (persona+perro en baja luz):

```bash
python3 -m ultralytics train \
  model=yolo26m.pt \
  data="/Users/lbpbp/Documents/New project/training/dog_night_data_template.yaml" \
  epochs=80 imgsz=1280 batch=4 device=mps \
  project="runs" name=dog_night_26m
```

- `device=mps` = Apple Silicon GPU (el usuario trabaja en Mac)
- El modelo fine-tuned se integra cambiando `model.weights` en el YAML de config

---

## Consideraciones de performance

- En CPU (Mac sin MPS en inference), `imgsz=640` + `detector_stride=6` es el balance recomendado
- Para `imgsz=1280` se necesita GPU o paciencia
- El modo fast (`f` o botón FAST) usa `detector_stride=8` y desactiva pose → mucho más fluido
- `realtime_lock` es para streams en vivo: salta frames si el procesamiento va más lento que el video

---

## Lo que NO está implementado (próximas fases)

- **Detección de armas**: el flag `weapons.enabled` existe pero necesita un modelo custom (`yolo_weapons.pt`) entrenado para `gun/knife`. COCO no detecta armas de forma confiable.
- **Acciones violentas reales**: la postura es una aproximación. Para detección real se necesita un video transformer (TimeSformer, VideoMAE, etc.).
- **Dashboard web**: no existe. Los eventos son archivos locales.
- **Integración n8n**: arquitectura documentada — el detector enviaría payload JSON al webhook de n8n, que distribuiría las alertas. No implementado todavía.
- **Multi-cámara**: el script procesa una fuente a la vez. Para multi-cámara habría que correr múltiples instancias.
