# ShotLab

Analiza la mecánica de tiro en baloncesto a partir de vídeos grabados con el móvil. Es de uso personal y familiar.

Todo el procesado se hace **en este servidor**, en CPU y por lotes. Los vídeos no se suben a ningún servicio externo.

## Estado

| Fase | Contenido | Estado |
|---|---|---|
| 1 | Normalización, pose, suavizado, ángulos, tiros, fases y release | **Hecho, pendiente de validar con vídeo real** |
| 1 | Informe con valoración y gráficas, vídeo con esqueleto | Hecho (rangos orientativos, a ajustar con vídeo lateral) |
| 1 | SQLite (historial por jugador) | Hecho |
| 1 | Visor web de solo lectura | Hecho |
| 2 | Balón (YOLO), release por separación del balón, ángulo y velocidad de salida, acierto | Hecho (pendiente de validar con vídeo lateral y trípode) |
| 3 | Varias cámaras: sincronización por palmada y releases, informe y vídeo combinados | Hecho (pendiente de probar con una grabación real con dos móviles) |
| 4 | Web con perfiles de jugador, historial y gráficas de evolución (solo lectura) | Hecho |
| 5 | Qué trabajar: fallo prioritario, ejercicios y mini-rutina; evolución del fallo | Hecho (umbrales provisionales, a ajustar con vídeo lateral) |
| — | Un clip por tiro con su propio análisis; aro automático y canastas vistas | Hecho (aro probado solo con una canasta de pared y cámara en mano) |

## Instalación

Necesitas Python 3.11 o superior y FFmpeg.

```bash
cd /config/workspace/ShootLab
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest          # tests (datos sintéticos)
```

La primera vez que se analiza un vídeo se descarga el modelo de pose de MediaPipe en `models/`. Es un fichero público de unos 30 MB y en esa descarga no se envía ningún dato tuyo.

## Uso

```bash
source .venv/bin/activate
python -m shotlab analyze data/videos/IMG_1234.MOV --player Ana --out data/out
```

### Opciones principales

| Opción | Por defecto | Qué hace |
|---|---|---|
| `--hand auto\|left\|right` | `auto` | Mano de tiro. Si la detección automática sale dudosa, el análisis lo avisa. |
| `--view side\|front\|back` | `side` | Vista de la cámara: lateral, frontal o trasera. Los ángulos 2D solo son fiables en vista lateral. |
| `--height-cm 152` | — | Estatura del jugador **el día de la grabación**. Se guarda con la sesión y añade la altura del release en cm (aproximada). |
| `--pose-fps 60` | 60 | Fps a los que se calcula la pose en todo el vídeo. Después, el release de cada tiro se recalcula a fps completo (120 o 240). |
| `--camera cam1` | `cam1` | Identificador de la cámara (para varias cámaras en la fase 3). |
| `--csv` | no | Guarda los datos también en CSV, además de Parquet. |
| `--set seccion.campo=valor` | — | Cambia cualquier umbral. Se puede repetir. |
| `--config umbrales.toml` | — | Fichero con umbrales. Puedes generar una plantilla con `python -m shotlab config > umbrales.toml`. |

Todos los umbrales están documentados en [`shotlab/config.py`](shotlab/config.py). Ejemplos:

```bash
# Más sensible para tiros suaves (niños, tiros cortos)
python -m shotlab analyze tiro.mov -p Pablo --set phases.min_wrist_speed=2.0
# Hay otra persona más cerca de la cámara: seguir a la de la izquierda
python -m shotlab analyze tiro.mov -p Pablo --set pose.initial_target=left
# Ver la configuración efectiva
python -m shotlab config --set signals.min_confidence=0.4
```

### Reanalizar sin recalcular la pose

Calcular la pose es lo lento (minutos). Para probar otros umbrales sobre una sesión ya analizada, usa:

```bash
python -m shotlab reanalyze data/out/<sesión> --set phases.min_wrist_speed=2.5
python -m shotlab reanalyze data/out/<sesión> --hand right --height-cm 160
```

Repite el suavizado, los ángulos, los tiros y las fases a partir de `keypoints_raw.parquet` en unos segundos, y sobrescribe los resultados de esa sesión. Se conservan el jugador, la estatura, la vista y la cámara, salvo que los cambies con estas opciones.

### Salida

Cada análisis crea su propia carpeta: `data/out/<jugador>_<fecha-grabación>_<vídeo>/`.

| Fichero | Contenido |
|---|---|
| `normalized.mp4` | Vídeo con fps constante, rotación aplicada, SDR y en H.264 |
| `audio.wav` | Audio mono, para sincronizar cámaras en la fase 3 |
| `video_meta.json` | Datos del original (fps, rotación, HDR…) y de la conversión |
| `keypoints_raw.parquet` | Keypoints por frame en píxeles, con su confianza |
| `keypoints_smooth.parquet` | Keypoints filtrados; `<kp>_ok` indica si hay dato real o interpolado |
| `angles.parquet` | Codo, rodilla, cadera, tronco, altura de la muñeca y velocidades |
| `release_windows.parquet` | Señales a fps completo alrededor de cada release |
| `session.json` | Jugador, estatura en esa fecha, fecha, cámara, vista y nº de tiros |
| `analysis.json` | Tiros con sus fases, release, métricas, confianza y avisos, más la configuración usada |
| `report.json` | Lo anterior, más la valoración de cada métrica, la consistencia entre tiros y un resumen en frases |
| `overlay.mp4` | Vídeo con el esqueleto (brazo de tiro en naranja), ángulos, fase actual, aviso de RELEASE y línea de tiempo |
| `plots/*.png` | Ángulos de todos los tiros alineados en el release, y valores tiro a tiro con su rango orientativo |

### Unidades

- **Ángulos**: grados, ángulo interno de la articulación (180° = extendida).
- **Alturas**: en *torsos*, es decir, múltiplos de la distancia hombros-caderas del propio jugador, medida frame a frame con una mediana móvil de 1 s (así no influye que la cámara se acerque o se aleje). También en fracción de su estatura estimada (`release_height_rel_stature`). Ambas se pueden comparar entre sesiones aunque los niños crezcan o la cámara esté a otra distancia.
- **Tiempos**: segundos. Las frecuencias de filtro y los umbrales de tiempo están en Hz y segundos, nunca en frames.

### Cómo se detecta el tiro

1. Se buscan **picos de velocidad vertical de la muñeca de tiro** en los que, además, la muñeca supera el hombro.
2. **Release**: el final de la extensión del codo, es decir, cuando su velocidad angular cae al 10 % del pico. Se calcula con precisión menor que un frame y después se afina a fps completo. Si el codo está ocluido, se estima por el final de la subida de la muñeca y se añade un aviso.
3. **Carga**: desde que empieza a flexionarse la rodilla hasta la máxima flexión.
4. **Subida**: desde la máxima flexión hasta el release.
5. **Follow-through**: desde el release hasta que la muñeca baja del hombro.

Cada tiro lleva una `confidence` entre 0 y 1 y una lista de `warnings`, por ejemplo por oclusiones o porque se ha tenido que usar un método alternativo.

### Valoración: qué está bien o mal

Cada métrica se compara con un **rango orientativo** (sección `[reference]` de la configuración; se puede cambiar con `--set reference.knee_flexion_deg=20,60`):

| Símbolo | Significado |
|---|---|
| ✓ | dentro del rango orientativo |
| ~ | fuera, pero cerca del límite (`reference.near_margin`) |
| ✗ | fuera del rango |
| ≈ | ángulo medido en una vista no lateral: se muestra pero no se valora |
| — | no medible (escorzo u oclusión) |

- Rangos por defecto:
  - codo en el release: 160–180°;
  - codo en el *set point*: 55–100°;
  - flexión de rodillas: 25–70°;
  - tronco en el release: −10° a 15°.
- Son referencias generales, **no normas**: dependen de la edad, la distancia y el tipo de tiro. Ajústalas a cada jugador.
- La **consistencia** entre tiros (desviación estándar) se valora como buena, aceptable o irregular, con umbrales `reference.sd_*`. Suele ser el indicador más útil.
- Los tiros con confianza menor que `reference.min_shot_confidence` (0,5) se muestran como «dudosos», pero no cuentan en las medias.

### Fiabilidad 2D: vista y escorzo

- **Vista estimada**: se calcula a partir de la anchura de hombros relativa al torso. De frente es ≈0,8; de lado, cercana a 0. Con eso se estima cuánto está girado el jugador respecto a la cámara (90° = lateral) y se avisa si no coincide con `--view`. Se guarda en `analysis.json` (`view_estimate`) para la sesión y para cada tiro.
- **Escorzo**: un ángulo de codo, rodilla o cadera solo se da si sus segmentos están a menos de 45° del plano de la imagen (`metrics.max_out_of_plane_deg`). Para comprobarlo, se compara la longitud proyectada de cada segmento con su longitud de referencia en el clip, ambas relativas al torso del mismo frame. Así no influyen ni el zoom ni la distancia. Si el segmento sale demasiado corto, la métrica queda en `null` y el tiro lleva un aviso. Es preferible no dar un dato a dar un 19° que no es real.

## Fase 2: balón, ángulo de salida y acierto

Necesita las dependencias opcionales, que ya están instaladas en este VPS:

```bash
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # PyTorch solo CPU
.venv/bin/pip install -e '.[ball]'
```

- **Detección**: YOLO11n preentrenado (COCO «sports ball»).
  - Solo se busca el balón entre 0,25 s antes y 1,8 s después de cada release, a 60 fps como máximo. Tarda unos 0,1 s por fotograma en este VPS.
  - Las detecciones se guardan en `ball_detections.parquet`, así que `reanalyze` no repite YOLO.
- **Release por el balón**: es el instante en que el centro del balón se separa más de 2 radios de la muñeca.
  - Es más preciso que el criterio del codo. En los primeros vídeos reales, el del codo llegaba unos 60 ms tarde.
  - El release del cuerpo se conserva en `ball.release_body`.
- **Ángulo y velocidad de salida**: salen de ajustar una parábola al vuelo libre durante los primeros 0,45 s.
  - La escala métrica se obtiene de la gravedad: la curvatura en px/s² frente a 9,81 m/s².
  - Para ajustar hacen falta al menos 4 puntos. Si el balón sale enseguida del encuadre, no hay ángulo.
  - Solo es fiable en **vista lateral**.
- **Acierto**: el aro se marca a mano, una vez por vídeo, porque la cámara está fija:
  ```bash
  python -m shotlab hoop-grid data/out/<sesión>          # genera plots/0_marcar_aro.png con cuadrícula
  # en el visor: lee el centro (x, y) y el diámetro del aro en píxeles
  python -m shotlab reanalyze data/out/<sesión> --hoop 512,180,60
  ```
  - Cuenta como dentro un cruce del balón hacia abajo por el plano del aro, dentro de él y sin rebote hacia arriba. Si el balón no se ve, el resultado queda en «?».
  - Se puede corregir o indicar a mano por tiro: `--made 1,0,?,1`. Lo manual manda sobre lo automático.
  - En vista lateral, un tiro que pasa por delante o por detrás del aro a la misma altura se confunde con un acierto. Para el acierto es mejor una cámara que vea el aro de frente o desde detrás (fase 3).

**Encuadre para la fase 2**: el balón tiene que verse **durante su vuelo**, al menos hasta que empieza a bajar, y, para el acierto, también el aro. Abre más el plano que para la fase 1 o usa una segunda cámara.

## Fase 3: varias cámaras

Graba con dos o más móviles a la vez, por ejemplo uno lateral y otro frontal o detrás del tirador viendo el aro, y **da una palmada fuerte al empezar**, delante de los dos. Cada cámara se analiza en 2D por separado y después se sincronizan:

```bash
# Todo en uno: analiza cada vídeo y los sincroniza (el primero es la referencia)
python -m shotlab analyze-multi lateral.mp4 frontal.mp4 -p Ana --height-cm 150 \
    --camera lateral --camera frontal --view side --view front --hoop - --hoop 300,210,70

# O, con sesiones ya analizadas:
python -m shotlab sync data/out/<sesión_lateral> data/out/<sesión_frontal>
```

- **Audio**: se calcula la correlación cruzada de la envolvente de ataques (palmada, botes) a 1 kHz.
  - Primero se busca en los primeros 20 s y, si la confianza es baja, en el audio completo.
  - Con audio real de exterior recupera el desfase con 1 ms de error.
  - El desfase máximo es `sync.max_lag_s` (30 s). Si empezaste a grabar con más diferencia, súbelo con `--set sync.max_lag_s=60`.
- **Silbato**: un silbato no es un sonido seco y su trino confunde a la correlación anterior. Si esta no es
  fiable, se alinea por la entrada de los sonidos sostenidos y se comprueba con el espectro que sea el mismo
  sonido en las dos cámaras (`sync.min_similarity`). Está calibrado con audio sintético: falta validarlo con
  grabaciones reales.
- **Tiros que una cámara no detecta**: desde atrás, el cuerpo suele tapar la muñeca y no se reconoce el tiro. Se
  añaden con los tiempos de la cámara de referencia (`guided`, marcados con un aviso y fuera de las medias), y así
  se buscan ahí el balón y el aro. Los ángulos de una cámara frontal o trasera nunca rellenan los de la lateral.
- **Clips**: uno por tiro, cortado del vídeo combinado (`clips/tiro_NN.mp4` en la carpeta del grupo). Son solo
  vídeo, no sesiones, para no repetir tiros en el historial.
- **Rehacer un grupo**: `python -m shotlab regroup data/out/<grupo>`, o el botón Reprocesar de la web.
- **Si no se puede sincronizar** (ni sonido ni tiros en común), esa cámara queda marcada como «sin
  sincronizar» y no entra en el informe ni en el vídeo combinados.
- **Ajuste fino con los releases**: se emparejan los tiros de las dos cámaras y se corrige con la mediana de las diferencias de release, hasta 120 ms. Así se absorbe el retraso entre audio y vídeo de cada móvil. Si no hay audio útil, se sincroniza solo con los releases.
- **Grupo**: carpeta `data/out/<jugador>_<fecha>_multi-Ncam/` con:
  - `sync.json`: desfases, método, confianza y tiros emparejados. El convenio es `t_referencia = t_cámara + offset_s`.
  - `report.json`: informe combinado, en el que **cada métrica sale de la cámara que mejor la ve** (ángulos de la lateral; acierto de la que ve el aro; se guarda en `metrics_source`).
  - `combined.mp4`: las cámaras sincronizadas lado a lado si son verticales, o una encima de otra si son horizontales.
- **Visor**: el grupo aparece como «N cámaras sincronizadas», con enlaces a la sesión de cada cámara.
- **Base de datos**: el grupo cuenta como una sola sesión y sus cámaras no, para no duplicar tiros. Si no se
  pudo sincronizar, cada cámara cuenta por separado.

## Fase 5: qué trabajar

Después de cada análisis, ShotLab busca el **fallo de técnica más relevante** del jugador y le propone 2 o 3 ejercicios y una **mini-rutina de unos 10 minutos**. En la siguiente sesión se vuelve a medir, y el perfil del jugador muestra si ese fallo ha mejorado. Es **orientativo, no un diagnóstico**.

### Catálogo de ejercicios

El catálogo vive en `data/drills.json`, **fuera de git y de la imagen**, y se genera a partir de tus publicaciones guardadas:

```bash
python -m shotlab drills build --source /ruta/a/data.json     # borrador (no pisa uno existente sin --force)
python -m shotlab drills list --fault timing_potencia [--home]
python -m shotlab drills check                               # valida campos, ids, fallos y niveles
```

- El borrador elige, para cada fallo, publicaciones de tiro por etiqueta y palabras clave.
- La descripción de cada ejercicio (`steps`) se escribe **a mano y con palabras propias**, nunca copiada de la publicación. Mientras no está revisado, el ejercicio lleva `draft: true`.
- `drills.example.json` muestra el formato con tres ejercicios inventados.

### Fallos que se detectan

| Fallo | Cómo se mide | Vista fiable |
|---|---|---|
| `timing_potencia`: piernas y brazos desconectados (tiro corto) | retraso de la subida de la muñeca respecto al inicio de la extensión de rodillas; empuje de rodillas que queda en el release | lateral |
| `arco_plano`: tiro plano | ángulo de salida del balón; inclinación del tronco en el release | lateral |
| `balon_lejos_cuerpo`: balón lejos del cuerpo o detrás de la cabeza | separación muñeca-hombros en la subida; muñeca por detrás de la línea de la nariz | lateral |
| `equilibrio_caida`: desequilibrio al caer | desplazamiento de los tobillos entre el inicio y el final del tiro | lateral o diagonal |
| `codo_alineacion`: codo abierto | separación lateral codo-muñeca en el armado; codo en el set point | frontal |
| `desvio_lateral`: posible mano guía | desvío del cruce del balón respecto al centro del aro | frontal o trasera (siempre orientativo) |

### Cómo decide (`[coach]` en `config.py`)

- Cada métrica se compara con la **línea base del propio jugador**: la mediana de sus mejores tiros (los acertados, si hay resultado) de sesiones anteriores o, si no hay historial, de la propia sesión. No se usan rangos ideales universales.
- Un fallo solo cuenta si afecta a **varios tiros**: 4 de cada 10 en series de 10 o más, o la mitad en series más cortas. Además, cada tiro tiene que separarse más de `z_threshold` desviaciones robustas del jugador.
- Con menos de `min_shots` tiros válidos (3) no se afirma nada.
- **Patrones físicos** (`structural_rules`): sirven para fallos que están en *todos* los tiros, que la línea base propia no puede detectar. Son dos: que las piernas terminen de empujar antes de que suba la muñeca, y que la muñeca quede por detrás de la cabeza.
- Como mucho hay **2 prioridades**, ordenadas por impacto y fiabilidad. Si la vista no es la adecuada, la prioridad se marca como *orientativa*.
- El punto de elevación del balón no se marca como fallo, porque depende de la situación.
- Por debajo de `child_height_cm` (160 cm) se añade una nota: en niños, un tiro corto puede ser falta de fuerza y no de técnica.

Los umbrales son **provisionales**: hasta ahora solo se han probado con vídeo diagonal a 30 fps.

### Uso

`coach` se ejecuta solo al final de `analyze` y `reanalyze`. Para regenerarlo sin recalcular la pose:

```bash
python -m shotlab coach data/out/<sesión>            # escribe focus en report.json y analysis.json
python -m shotlab coach data/out/<sesión> --dry-run  # solo muestra el resultado
python -m shotlab coach data/out/<sesión> --set coach.structural_rules=false
```

- **Salida**: la sección `focus` de `report.json` contiene las prioridades, la evidencia (métrica, tiros afectados y valor frente a la línea base), los ejercicios y la rutina. El resumen del informe empieza por «Prioridad de la sesión».
- **Visor**: la ficha de cada sesión tiene un bloque «Qué trabajar», con enlace a la publicación original de cada ejercicio. El perfil del jugador muestra si el fallo prioritario de la sesión anterior ha **mejorado, empeorado o se mantiene**, con la gráfica de su métrica.

## Un clip por tiro

Si un vídeo tiene varios tiros, al terminar `analyze` se corta cada uno **del vídeo original**: 5 s antes y 5 s después, cortando en el punto medio si se solapa con el siguiente. Cada clip se analiza **como una sesión propia**, en `data/out/<sesión>_tiro01`, `…_tiro02`, etc.

```bash
python -m shotlab clips data/out/<sesión>      # para un vídeo ya analizado (busca el original en data/videos/)
python -m shotlab analyze video.mov -p Ana --no-clips
```

- El vídeo completo enlaza a sus clips, y cada clip a su vídeo. En la base de datos cuentan los clips, así que cada tiro cuenta una sola vez.
- **Qué trabajar**:
  - El vídeo completo mantiene las prioridades, porque un fallo se define por repetirse en varios tiros.
  - Cada clip muestra «este tiro frente a tu forma habitual»: cada medida de ese tiro frente a la mediana de tus tiros anteriores, marcando las que se desvían y si coinciden (★) con la prioridad del vídeo completo.

## Aro automático y canastas vistas

Si no marcas el aro con `--hoop`, ShotLab lo busca solo con un detector de aros. Además recorre el vídeo buscando el **balón que atraviesa el aro**, con independencia de que se reconozca el tiro, lo que sirve también para tiros grabados desde detrás.

- El aro se sigue aunque la cámara se mueva: se filtra por tamaño y por consenso de posición, y se interpola en el tiempo.
- **Canasta**: el balón cruza el plano del aro hacia abajo y por dentro. **Fallo**: llega al aro bajando y no lo atraviesa.
- Cada canasta se asocia al tiro detectado que la precede (`ball.basket_link_s`). Las que no tienen tiro se cuentan en el informe como «sin tiro detectado».

**Modelo**: [E-BARD detection models](https://huggingface.co/GabrieleGiudici/E-BARD-detection-models) (YOLOv8n; clases balón, aro, jugador y árbitro), de Gabriele Giudici, con licencia **CC-BY-4.0**. Se usa la exportación **ONNX**, que no ejecuta código al cargarse; los `.pt` son *pickle* y no se usan. El modelo no va en git ni en la imagen. Para instalarlo:

```bash
B=https://huggingface.co/GabrieleGiudici/E-BARD-detection-models/resolve/main
curl -L -o models/ebard_yolov8n.onnx $B/BODD_yolov8n_0001.onnx
sha256sum models/ebard_yolov8n.onnx   # 5201171a4e76e770d26b52455981bdabc4595fc74dcf65cd664bcf73e634b230
.venv/bin/pip install -e '.[ball]'     # incluye onnxruntime
```

Sin el modelo, todo funciona igual, pero sin aro automático. Con la canasta de pared de los primeros vídeos, el aro se detecta en 3 de cada 4 fotogramas, pero con confianza baja. Por eso el umbral es bajo (`ball.hoop_conf = 0.05`) y la consistencia temporal descarta los falsos positivos.

## Historial (SQLite)

Cada análisis se vuelca al final a `data/shotlab.db`, con jugadores, estatura por fecha, sesiones, tiros y métricas. Si el volcado falla, el análisis no se pierde: la fuente de verdad son las carpetas de sesión.

```bash
python -m shotlab players                         # jugadores, nº de sesiones y tiros válidos, última estatura
python -m shotlab history -p Ana                  # evolución por sesión: media y DE de cada métrica
python -m shotlab history -p Ana -m elbow_at_release_deg -m load_to_release_s
python -m shotlab db sync                         # reconstruye la BD desde data/out (y quita sesiones borradas)
```

- Solo cuentan los tiros con confianza suficiente.
- Los ángulos medidos en vista no lateral se marcan con `≈`.
- Las métricas se guardan en formato largo (tiro, clave, valor, valoración), así que las de fases futuras se añaden sin cambiar el esquema.

## Copiar vídeos al servidor

Copia los vídeos a `data/videos/`. La carpeta `data/` está en `.gitignore`.

**Desde un ordenador**, con `scp` o `rsync`:

```bash
scp IMG_1234.MOV usuario@mi-vps:/config/workspace/ShootLab/data/videos/
rsync -avP ~/Videos/tiros/ usuario@mi-vps:/config/workspace/ShootLab/data/videos/
```

**Sacar el vídeo del iPhone sin perder calidad ni fps.** Esto es lo más importante:

- **Mac**: pásalo por AirDrop y, antes de enviar, entra en *Opciones* y activa *Todos los datos de fotos*. También puedes usar la app *Captura de Imagen* con el cable.
- **Windows**: conecta el cable y copia desde `DCIM` con el Explorador.
- **No lo envíes por WhatsApp, Telegram ni por correo.** Recomprimen el vídeo y la cámara lenta llega a 30 fps «estirada».
- Si exportas la cámara lenta desde la app Fotos de forma normal, también puede salir a 30 fps. ShotLab avisa cuando el vídeo es de menos de 60 fps.

**Android**: copia el fichero original desde `DCIM/Camera` por cable (MTP), sin compartirlo por apps.

## Consejos de grabación

- **Cámara lateral**, perpendicular a la dirección de tiro y **del lado del brazo de tiro**, a la altura de la cadera (≈1 m), sobre un trípode o apoyada. Así el codo y la rodilla se ven sin oclusiones.
- **Encuadre**: el jugador entero, de pies a manos con los brazos estirados y el salto, con algo de margen. El jugador debe ocupar al menos la mitad del alto de la imagen. La orientación vertical u horizontal da igual. Si se va a moverse entre tiros, abre más el plano y no hagas zoom.
- **Fps**: lo ideal son 120 o 240 (cámara lenta) para el release; el mínimo, 60. A 30 fps el release tiene una incertidumbre de ±17 ms o más.
- **Luz**: mucha luz y uniforme. Con poca luz el móvil alarga la exposición y la muñeca sale borrosa justo en el release. Evita el contraluz (no grabes contra una ventana o el sol) y, si es posible, que la ropa contraste con el fondo.
- **Otras personas**: mejor que quien recoge rebotes no pase entre la cámara y el tirador. Si hay alguien más cerca de la cámara, usa `--set pose.initial_target=left|right|center`.
- **Varios tiros por vídeo**: sin problema. Deja al menos 1,5 s entre tiros (umbral `phases.min_shot_separation_s`).
- **Dos cámaras**: da una palmada fuerte al empezar, delante de las dos. Una lateral, del lado del brazo de tiro, mide el cuerpo y el ángulo de salida; la otra, de frente o detrás del tirador con el aro en el encuadre, mide el acierto. Las dos fijas.

## Visor web

```bash
python -m shotlab serve --dir data/out --port 8090
```

- Muestra la lista de sesiones (jugador, fecha y vídeo). Al abrir una sesión, aparecen el **resumen** con lo que está bien y lo que hay que mejorar, el vídeo con el esqueleto (`overlay.mp4`), con avance frame a frame y cámara lenta, la tabla de métricas con la valoración de cada tiro (✓ ~ ✗ ≈ —), la media y la consistencia, y las gráficas. Pulsando `#n` se salta a ese tiro en el vídeo.
- **Jugadores (fase 4)**: la portada lista los jugadores de `shotlab.db`. Al abrir uno (`#/p/<id>`) se ve:
  - cifras clave: sesiones, tiros válidos, % de aciertos y estatura con su cambio desde la primera medida;
  - **una gráfica de evolución por métrica**: la media de cada sesión ± su desviación (la consistencia), cada tiro como un punto gris, la banda del rango orientativo y un marcador hueco (≈) en las sesiones grabadas en vista no lateral. Tienen tooltip con ratón y teclado, y una tabla equivalente;
  - la evolución de la estatura y del % de aciertos;
  - la lista de sesiones con enlace a cada una.
- La base de datos se abre en **solo lectura** (`mode=ro`) y funciona sobre el volumen `:ro` del contenedor. Por defecto se busca en `shotlab.db` junto a `--dir`, o se indica con `--db`. Si no existe, el visor muestra solo las sesiones.
- Pensado para verse en el móvil. No puede escribir ni borrar nada.
- **Seguridad**:
  - Por defecto solo escucha en `127.0.0.1`.
  - Solo sirve una lista cerrada de ficheros de cada sesión (vídeo, JSON y PNG). Valida los nombres y comprueba que la ruta real está dentro de `--dir`, también si hay enlaces simbólicos.
  - Añade cabeceras CSP, `nosniff` y `noindex`.
  - Si escucha en otra interfaz (`--host 0.0.0.0`), **se niega a arrancar** sin `SHOTLAB_USER` y `SHOTLAB_PASSWORD`, que activan la autenticación básica. La contraseña debe tener 12 caracteres o más.

### Crear sesiones desde la web (modo escritura)

```bash
python -m shotlab serve --dir data/out --port 8090 --write     # o SHOTLAB_WRITE=1
```

Con `--write` el visor deja de ser solo de lectura y añade:

- **Nueva sesión** (`#/new`): eliges o creas un jugador, con su estatura de ese día y su mano, y añades
  uno o varios vídeos (hasta 4), indicando en cada uno si es **lateral, frontal o trasero**. La subida va
  en streaming, con barra de progreso, un tamaño máximo (`SHOTLAB_MAX_UPLOAD_MB`, 4096 por defecto) y solo
  extensiones de vídeo. Un vídeo subido que no llega a formar sesión se borra pasado un día.
  - **Un vídeo**: se analiza solo y, si quieres, se parte en un clip por tiro.
  - **Varios vídeos**: son cámaras que grabaron a la vez. Se analizan y se **sincronizan por el sonido**
    (ver la fase 3) en una sola sesión, con el informe y el vídeo combinados. Hay un clip por tiro, con todas las cámaras a la vez. Si no
    hay un sonido común claro se avisa, y no se genera el vídeo combinado.
- **Análisis** (`#/jobs`): una cola que analiza los vídeos de uno en uno, en un proceso aparte
  (`python -m shotlab analyze`), con el estado y el registro en vivo. Sobrevive a reinicios: los
  trabajos a medias vuelven a la cola.
- **Corregir mano, aro y resultado** (en cada sesión): confirmas la mano de tiro, marcas el aro tocándolo
  sobre el vídeo e indicas si entró cada tiro. Al guardar se reprocesa la sesión.
  - El aro se marca por tiro (`ball.hoop_marks`): cada tiro usa la marca más cercana en el tiempo, así que
    basta una si la cámara no se movió. Con varias cámaras, márcalo en la frontal o la trasera.
  - El resultado a mano (`ball.made_marks`) manda sobre el automático y cuenta en los aciertos de la sesión
    aunque la confianza del tiro sea baja.
- En cada sesión hay dos botones:
  - **Reprocesar**: repite el análisis sin recalcular la pose, también en sus clips.
  - **Borrar sesión**: borra la sesión con sus clips, su vídeo subido y sus filas en `shotlab.db`, y
    pide confirmación antes.
- **Usuarios** (`#/users`, solo administradores): papel (administrador o usuario), activar o desactivar,
  y dueño de cada jugador.

Usuarios y permisos:

- **Cuentas propias** en `data/web.db`, con usuario y contraseña. Las contraseñas se guardan con scrypt y
  sal, y deben tener al menos 10 caracteres. No dependen de ningún proxy: funcionan en local, en Docker o
  detrás de Authelia, que sigue siendo opcional como barrera extra.
- El primer administrador se crea en el servidor:

  ```bash
  python -m shotlab user add papa --admin    # pide la contraseña
  python -m shotlab user list
  python -m shotlab user passwd papa
  ```

  Después, los administradores crean las demás cuentas desde la web (`#/users`). Cada usuario puede cambiar
  su contraseña en «Mi cuenta».
- La sesión se guarda en una cookie `HttpOnly` y `SameSite=Strict`, que es `Secure` por HTTPS
  (`SHOTLAB_COOKIE_SECURE=1`) y dura 30 días. Cambiar la contraseña o desactivar la cuenta cierra sus
  sesiones. Tras 8 intentos fallidos se bloquea la entrada durante 10 minutos.
- Cada jugador tiene un dueño. Un usuario solo ve, sube, reprocesa y borra lo de sus jugadores. Los
  administradores ven todo y asignan dueño a los jugadores creados con el CLI. Siempre queda al menos un
  administrador activo.
- La cola de análisis también está en `web.db`, separado de `shotlab.db`, que se puede reconstruir con
  `db sync`. Los vídeos subidos van a `data/uploads/` y los registros a `data/jobs/`.
- **Protección de las rutas que escriben**:
  - exigen la cabecera `X-ShotLab` y el mismo origen (contra CSRF);
  - los nombres se validan;
  - los borrados solo actúan dentro de `--dir`;
  - el registro que ve el usuario no muestra rutas del servidor.
- Sin `--write` no existe ninguna de estas rutas: el visor sigue siendo de solo lectura.

### Acceso recomendado: túnel SSH

Desde tu ordenador o el móvil, no hay que abrir ningún puerto:

```bash
ssh -N -L 8090:localhost:8090 usuario@mi-vps
# y en el navegador: http://localhost:8090
```

En el móvil puedes hacer lo mismo con un cliente SSH que permita reenvío de puertos, como Termius o Blink en iOS, o JuiceSSH y Termux en Android.

### Si ShotLab corre dentro de un contenedor Docker (este VPS)

El contenedor tiene su propia red. Un túnel a `localhost:8090` del host no llega al `127.0.0.1` del contenedor y da *Connection refused*. Para resolverlo:

```bash
scripts/visor-docker.sh        # escucha en la IP del contenedor, con autenticación, en segundo plano
scripts/visor-docker.sh stop   # lo para
```

- El script muestra la IP del contenedor (en este VPS, `172.30.0.5`) y el túnel que hay que abrir: `ssh -N -L 8090:172.30.0.5:8090 usuario@tu-vps`.
- Las credenciales están en `/config/.shotlab-viewer.env`, con permisos 600 y fuera del repositorio. Si el fichero no existe, el script lo crea con una contraseña aleatoria.
- El puerto **no se publica a Internet**: solo es accesible desde el host y desde los contenedores de su misma red Docker, y por eso lleva igualmente usuario y contraseña.
- La IP puede cambiar si se recrea el contenedor. El script la vuelve a calcular cada vez.

### Alternativa: HTTPS con proxy inverso

La autenticación básica sin HTTPS envía la contraseña en claro, así que solo tiene sentido detrás de TLS. El visor sigue escuchando en local y el proxy (Caddy, nginx…) publica el HTTPS. Ejemplo con Caddy, que obtiene el certificado solo:

```
shotlab.midominio.es {
    reverse_proxy 127.0.0.1:8090
}
```

```bash
export SHOTLAB_USER=familia SHOTLAB_PASSWORD='una-clave-larga-y-unica'
python -m shotlab serve --dir data/out --port 8090   # sigue en 127.0.0.1
```

Con proxy, activa la autenticación igualmente, sea en el visor (variables de entorno) o en el propio proxy (`basic_auth` en Caddy).

## Datos, privacidad y copias de seguridad

Los vídeos son de menores:
- Nunca se suben al repositorio (`data/` está en `.gitignore`) ni a servicios externos.
- No pongas `data/` en `/config/www`, que es la raíz de una web pública de este servidor.
- La web de la fase 4 llevará autenticación.

**Persistencia**: `/config` es un *bind mount* del disco del host, así que persiste aunque se recree el contenedor. La raíz del contenedor (`/`) no persiste. FFmpeg y Python vienen en la imagen, y el entorno `.venv` está dentro de `/config`.

**Copias de seguridad**. Propuesta:

1. **rsync a un equipo tuyo**, por ejemplo un NAS o un ordenador de casa. Es lo más sencillo y ya está instalado. Lanzado desde tu equipo, trae los datos:
   ```bash
   rsync -aH --delete usuario@mi-vps:/config/workspace/ShootLab/data/ /ruta/backup/shotlab-data/
   ```
   Para tener historial, combínalo con instantáneas del destino (Time Machine, snapshots del NAS) o cambia el destino por fecha usando `--link-dest`.
2. **restic** (recomendado si el destino no es tuyo del todo, o para tener versiones): copias cifradas, deduplicadas y con versiones, a un disco o servidor propio por SFTP. Los datos salen cifrados y la clave no sale del VPS.
   ```bash
   # restic no está en la imagen: descarga el binario estático en /config/bin para que persista
   export RESTIC_REPOSITORY=sftp:usuario@mi-nas:/backups/shotlab
   export RESTIC_PASSWORD_FILE=/config/.restic-pass     # chmod 600
   restic init                                           # una vez
   restic backup /config/workspace/ShootLab/data --exclude '*/normalized.mp4'
   restic forget --keep-daily 7 --keep-weekly 8 --keep-monthly 12 --prune
   ```
   El `--exclude` es opcional: los vídeos normalizados se pueden regenerar a partir de los originales.

No uses servicios de almacenamiento en la nube si no cifras antes los datos (restic lo hace).

## Despliegue

Cada release publicada en GitHub (`.github/workflows/release.yml`) construye la imagen
`ghcr.io/johnlobo/shotlab` y la despliega en vps1 por SSH, con una clave cuyo único permiso es
ejecutar `deploy-app shotlab`. El contenedor sirve la web en **modo escritura**
(`deploy/compose.yml`), tras Caddy + Authelia (`deploy/Caddyfile.snippet`):

- `data/` va montado en escritura;
- `models/` va en solo lectura;
- las cuentas son propias y el primer administrador se crea con
  `docker exec -it shotlab python -m shotlab user add <nombre> --admin`;
- Caddy debe admitir subidas grandes.

El CLI del entorno de desarrollo sigue funcionando sobre los mismos datos.

La imagen nunca contiene vídeos ni resultados: `data/` y `models/` son volúmenes.
`SHOTLAB_TRUSTED_PROXY=1` permite escuchar en `0.0.0.0` sin contraseña propia **solo** porque
un proxy autentica delante; sin esa variable el visor se niega a arrancar expuesto.

```bash
gh release create v0.2.0 --generate-notes
```
