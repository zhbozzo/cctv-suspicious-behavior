# Entrenar YOLO26 para noche (person+dog)

## 1) Dataset
- Etiqueta tus videos nocturnos de tus camaras en formato YOLO.
- Estructura:
  - `images/train`, `images/val`
  - `labels/train`, `labels/val`
- Usa `training/dog_night_data_template.yaml` como base y cambia `path`.

## 2) Comando de entrenamiento

Modelo configurado para este proyecto:

```bash
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 -m ultralytics train \
  model=yolo26m.pt \
  data="/Users/lbpbp/Documents/New project/training/dog_night_data_template.yaml" \
  epochs=80 imgsz=1280 batch=4 device=mps \
  project="/Users/lbpbp/Documents/New project/runs" name=dog_night_26m
```

## 3) Exportar mejor checkpoint

```bash
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 -m ultralytics export \
  model="/Users/lbpbp/Documents/New project/runs/dog_night_26m/weights/best.pt" format=onnx
```

## 4) Integrar al pipeline
- Cambia `model.weights` en tu config nocturna por el `best.pt` entrenado.
- Mantén `dog_assist` activo hasta validar que el nuevo modelo ya detecta perros estable.
