# ShotLab: contexto para retomar el proyecto

Análisis de la mecánica de tiro en baloncesto a partir de vídeo del móvil. Uso personal y familiar
(el usuario, sus dos hijos), sin fin comercial. Responde en español.

## Dónde vive cada cosa
- **Código:** GitHub `johnlobo/shotlab` (público). Rama `main`. Este clon está en el contenedor
  `z80-dev` de vps1 (`/config/workspace/ShootLab`) y sigue `origin/main`. `gh` está autenticado aquí:
  se puede hacer push y release, pero solo cuando el usuario lo pide ("commit, push & release").
- **Datos (nunca a git):** `data/` (vídeos, resultados, `shotlab.db`) y `models/`. Son vídeos de menores:
  nada público, nada a servicios externos. Ya están en `.gitignore` y `.dockerignore`.
- **Análisis:** se ejecuta aquí con el CLI (`.venv`, `python -m shotlab analyze ...`). Tests: `python -m pytest`.
- **Web:** contenedor `shotlab` en vps1 (imagen `ghcr.io/johnlobo/shotlab`), en
  `https://shotlab.vps1.digitalpartners.es`, detrás de Caddy + Authelia. Funciona en modo escritura
  (`SHOTLAB_WRITE=1`): monta `data/` en escritura y `models/` en solo lectura. Lo que analices aquí
  aparece allí sin desplegar nada. Las cuentas son propias de la app (`data/web.db`); Authelia delante
  es solo una barrera extra opcional.

## Estado por fases
1. Pose (MediaPipe), suavizado, ángulos, tiros, fases, release, informe, vídeo con esqueleto, SQLite: hecho.
2. Balón (YOLO), release por separación balón-muñeca, ángulo y velocidad de salida, acierto: hecho.
3. Varias cámaras, sincronización por palmada (audio) y release, informe y vídeo combinados: hecho.
4. Web con perfiles de jugador, historial y gráficas de evolución (solo lectura sobre `shotlab.db`, `mode=ro`;
   gráficas SVG en el navegador, `shotlab/web/static/charts.js`): hecho.

5. Qué trabajar: fallo prioritario, ejercicios y mini-rutina (`faults.py`, `drills.py`, `coach.py`, comandos
   `drills` y `coach`, bloque en el visor y evolución del fallo en el perfil): hecho, con umbrales provisionales.

6. Un clip por tiro (±5 s del original) analizado como sesión propia (`clips.py`); aro automático con el
   modelo E-BARD en ONNX (CC-BY-4.0, en `models/`, fuera de git e imagen; NO usar los `.pt`, son pickle) y
   canastas vistas con independencia del tiro (`ball.scan_baskets`): hecho.

7. Sesiones desde la web: está hecho, con `serve --write`. Incluye:
   - cuentas locales en `data/web.db` (scrypt, cookie de sesión) y comando `user add|passwd|list`;
     así no depende de Authelia;
   - jugadores con dueño en `data/web.db`;
   - subida de vídeos en streaming;
   - una cola que analiza de uno en uno con el CLI en un subproceso (`shotlab/web/worker.py`);
   - reprocesar, borrar y gestionar usuarios.

   El código está en `shotlab/web/accounts.py`, `worker.py` y `static/studio.js`.

8. Varias cámaras desde la web: una sesión admite hasta 4 vídeos, cada uno lateral, frontal o trasero.
   - Primero se sube cada vídeo (`POST /api/uploads`, deja un `pending.json`) y luego `POST /api/sessions`
     crea un único trabajo, que ejecuta `analyze-multi`.
   - Sincronización por audio: palmada y, si falla, silbato (`sync.sustained_offset`, con comprobación
     espectral). Sin sonido ni tiros en común, el grupo queda con `synced: false` y sin vídeo combinado.
   - En `shotlab.db` cuenta el grupo y no sus cámaras (`storage.is_group`).
   - Tiros que una cámara no ve (típico en la trasera: el cuerpo tapa la muñeca): `phases.add_guided_shots`,
     con los tiempos de la referencia. No cuentan en las medias ni en el cálculo del desfase.
   - Clips por tiro cortados del vídeo combinado (`clips.make_group_clips`), sin crear sesiones.
   - Reprocesar un grupo: reanaliza cada cámara y ejecuta `regroup` en la misma carpeta.

Estado a 2026-12-24:
- v0.7.2 publicada el 2026-12-25 (varias cámaras por sesión, con clips; mano, aro y resultado corregibles en la web), en modo escritura.
- Hay 1 cuenta de administrador en `web.db`.
- Los análisis desde la web fallaban en la v0.6.0: a la imagen le faltaban `libegl1` y `libgles2`, que
  MediaPipe necesita (detectado el 2026-12-24 con la primera subida real; corregido en el Dockerfile).
- Los jugadores creados con el CLI solo los ve el admin hasta que les asigne dueño en «Usuarios».

Pendiente:
- Validar las fases 2, 3 y 5 con vídeo lateral con trípode (ver README).
- Confirmar las 7 canastas detectadas en el vídeo de 6 tiros (las de 55,7 s y 67,1 s son dudosas).
- Validar la sincronización por palmada y por silbato con dos móviles de verdad.
- Primera subida real desde el móvil: comprobar el tamaño, el tiempo de análisis y la memoria (3 GB) en
  el contenedor.

## Fase 5: decisiones
- Línea base = mejores tiros del propio jugador (acertados si hay resultado) en sesiones anteriores, o la
  propia sesión. Sin rangos ideales universales: las publicaciones no dan números fiables.
- Un fallo exige afectar a 4 de cada 10 tiros (o la mitad en series cortas) y superar `z_threshold`
  desviaciones robustas; mínimo `min_shots`; como mucho 2 prioridades; orientativo si la vista no sirve.
- Patrones físicos (`coach.structural_rules`) para fallos presentes en todos los tiros: provisionales
  hasta tener más vídeos.
- El punto de elevación del balón no es un fallo. Nota de cautela para niños (`child_height_cm`).
- `coach` lee los ficheros de la sesión (no recalcula la pose) y añade métricas `coach_*` a los tiros, que
  la base de datos guarda como línea base futura.

## Web: reglas
- Sin `--write`, el visor es de solo lectura: ninguna ruta escribe ni borra y la lista de ficheros
  servidos es cerrada.
- Con `--write` (pedido por el usuario el 2026-12-10), cada usuario solo ve y gestiona sus jugadores; los
  admins, todo.
- Toda ruta que escribe:
  - exige `X-ShotLab: 1` y mismo origen;
  - valida nombres;
  - solo borra dentro de `--dir` o `data/uploads`.
- `shotlab.db` sigue siendo un volcado que se reconstruye. La propiedad de los jugadores y la cola están
  en `web.db`.

## Despliegue
- CI (`.github/workflows/ci.yml`): pytest en cada push/PR a `main`.
- Release (`release.yml`): al publicar una release de GitHub construye la imagen y la despliega con
  `deploy-app shotlab` por SSH. Publica con `gh release create vX.Y.Z --generate-notes` (lo hace el usuario
  o una sesión con GitHub). Versión actual: v0.7.2 (2026-12-25).
- Si falla el pull por red, repetir en vps1: `cd ~/docker/shotlab && docker compose pull && docker compose up -d` (o relanzar el job: `gh run rerun <id> --failed`).
- Archivos de servidor en el repo: `deploy/compose.yml` y `deploy/Caddyfile.snippet`.

## Reglas
- El historial es público: no incluir nombres reales de los niños, vídeos, rutas con datos ni credenciales
  (usa nombres de ejemplo como Ana y Pablo).
- **Catálogo de ejercicios:** `data/drills.json` se genera de las publicaciones guardadas del usuario y
  NUNCA va a git ni a la imagen (ni textos copiados, ni transcripciones, ni enlaces a sus guardados). En el
  repo solo `drills.example.json` con ejemplos inventados. Los `steps` se escriben con palabras propias.
- Umbrales en `shotlab/config.py`, sobreescribibles por CLI (`--set seccion.campo=valor`).
- Cambios pequeños con commits por hito y tests con datos sintéticos.
