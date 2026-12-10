# ShotLab: contexto para retomar el proyecto

Análisis de la mecánica de tiro en baloncesto a partir de vídeo del móvil. Uso personal y familiar
(el usuario, sus dos hijos), sin fin comercial. Responde en español.

## Dónde vive cada cosa
- **Código:** GitHub `johnlobo/shotlab` (público). Rama `main`. Este clon está en el contenedor
  `z80-dev` de vps1 (`/config/workspace/ShootLab`) y sigue `origin/main`. Desde aquí no hay credenciales
  de GitHub: no se puede `git push`; haz commits locales y avisa al usuario para publicar.
- **Datos (nunca a git):** `data/` (vídeos, resultados, `shotlab.db`) y `models/`. Son vídeos de menores:
  nada público, nada a servicios externos. Ya están en `.gitignore` y `.dockerignore`.
- **Análisis:** se ejecuta aquí con el CLI (`.venv`, `python -m shotlab analyze ...`). Tests: `python -m pytest`.
- **Visor web de solo lectura:** contenedor `shotlab` en vps1 (imagen `ghcr.io/johnlobo/shotlab`), en
  `https://shotlab.vps1.digitalpartners.es` detrás de Caddy + Authelia. Monta `data/` en solo lectura:
  lo que analices aquí aparece allí sin desplegar nada. `SHOTLAB_TRUSTED_PROXY=1` solo se usa porque
  Authelia autentica delante.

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

Fases 2, 3 y 5 pendientes de validar con vídeo lateral con trípode (ver README).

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

## Fase 4: alcance acordado
Solo lectura ampliada sobre `shotlab.db` (perfiles, historial por jugador, evolución de métricas), dentro
del visor actual (`shotlab/web/`). **No incluye** subir vídeos ni lanzar análisis desde la web (abre rutas de
escritura y exige cola de trabajos); queda como posible fase 5 si el usuario lo pide. El visor debe seguir
sin rutas que escriban o borren y con la lista cerrada de ficheros servidos.

## Despliegue
- CI (`.github/workflows/ci.yml`): pytest en cada push/PR a `main`.
- Release (`release.yml`): al publicar una release de GitHub construye la imagen y la despliega con
  `deploy-app shotlab` por SSH. Publica con `gh release create vX.Y.Z --generate-notes` (lo hace el usuario
  o una sesión con GitHub). Versión actual: v0.5.2.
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
