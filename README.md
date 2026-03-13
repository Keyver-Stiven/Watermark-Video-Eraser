# Watermark Video Eraser

Detecta y elimina marcas de agua **estáticas** de videos usando análisis de frames + inpainting.

---

## Instalación rápida

```bash
# 1. Instalar dependencias de Python
pip install -r requirements.txt

# 2. Instalar ffmpeg (recomendado para preservar audio)
#    Descarga: https://www.gyan.dev/ffmpeg/builds/
#    Agrega la carpeta bin/ al PATH de Windows

# 3. Ejecutar
python app.py
```

---

## Requisitos del sistema

- Python 3.10+
- NVIDIA GTX 1650 o superior (usa CPU si no hay GPU)
- ffmpeg en PATH (opcional, solo para preservar audio)


## Limitaciones conocidas

- Diseñado para marcas **fijas** (mismo lugar en todos los frames)
- No funciona bien con marcas animadas o que se mueven
- Fondos muy complejos debajo de la marca pueden verse imperfectos
