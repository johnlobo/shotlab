# Imagen de ShotLab: el visor web (CMD) y, con otro comando, el CLI de análisis.
FROM python:3.12-slim-bookworm
LABEL org.opencontainers.image.source="https://github.com/johnlobo/shotlab"

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libgl1 libegl1 libgles2 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# PyTorch solo CPU (la versión por defecto trae CUDA y pesa varios GB).
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY shotlab ./shotlab
RUN pip install --no-cache-dir ".[ball]"

# Datos (vídeos de menores) y modelos NUNCA van en la imagen: se montan como volúmenes.
RUN useradd --uid 1000 --create-home shotlab
USER shotlab
WORKDIR /work
EXPOSE 8090
ENTRYPOINT ["python", "-m", "shotlab"]
CMD ["serve", "--dir", "data/out", "--host", "0.0.0.0", "--port", "8090"]
