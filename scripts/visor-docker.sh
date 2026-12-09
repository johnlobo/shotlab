#!/usr/bin/env bash
# Arranca el visor dentro del contenedor Docker, escuchando en la IP del contenedor
# (accesible desde el host del VPS y, por túnel SSH, desde tu ordenador), con autenticación.
#
#   scripts/visor-docker.sh          # arranca (o reinicia) el visor en segundo plano
#   scripts/visor-docker.sh stop     # lo para
#
# Credenciales en /config/.shotlab-viewer.env (SHOTLAB_USER y SHOTLAB_PASSWORD, permisos 600).
# Si no existe, se crea con una contraseña aleatoria.
set -euo pipefail
cd "$(dirname "$0")/.."
ENV_FILE=${SHOTLAB_ENV_FILE:-/config/.shotlab-viewer.env}
PORT=${PORT:-8090}
LOG=${LOG:-/config/.shotlab-viewer.log}

pkill -f "shotlab serve --dir data/out" 2>/dev/null || true
[ "${1:-}" = "stop" ] && { echo "Visor parado."; exit 0; }

if [ ! -f "$ENV_FILE" ]; then
  umask 077
  printf 'SHOTLAB_USER=familia\nSHOTLAB_PASSWORD=%s\n' \
    "$(python3 -c 'import secrets; print(secrets.token_urlsafe(18))')" > "$ENV_FILE"
  echo "Creadas credenciales nuevas en $ENV_FILE"
fi
chmod 600 "$ENV_FILE"
IP=$(awk '/32 host/ {print f} {f=$2}' /proc/net/fib_trie | sort -u | grep -v '^127\.' | head -1)
[ -n "$IP" ] || { echo "No se pudo averiguar la IP del contenedor" >&2; exit 1; }
set -a; . "$ENV_FILE"; set +a
setsid nohup .venv/bin/python -m shotlab serve --dir data/out --host "$IP" --port "$PORT" \
  > "$LOG" 2>&1 < /dev/null &
sleep 2
cat "$LOG"
echo
echo "Desde tu ordenador:  ssh -N -L $PORT:$IP:$PORT usuario@tu-vps"
echo "y abre:              http://localhost:$PORT   (usuario: $SHOTLAB_USER; contraseña en $ENV_FILE)"
