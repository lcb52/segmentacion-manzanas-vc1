# Segmentación de manzanas mediante visión por computador clásica (VC1)

Este repositorio compara seis métodos de segmentación de manzanas basados en técnicas clásicas de visión por computador (sin redes neuronales). El flujo de trabajo cubre el preprocesado de las imágenes, la búsqueda de hiperparámetros con validación cruzada, la evaluación sobre un conjunto de test externo y la generación de figuras para el informe y la presentación.

## Contenido

1. [Descripción general](#1-descripción-general)
2. [Estructura del repositorio](#2-estructura-del-repositorio)
3. [Requisitos e instalación](#3-requisitos-e-instalación)
4. [Ejecución](#4-ejecución)
5. [Metodología](#5-metodología)
6. [Métodos implementados](#6-métodos-implementados)
7. [Métricas](#7-métricas)
8. [Resultados](#8-resultados)
9. [Reproducibilidad](#9-reproducibilidad)
10. [Solución de problemas](#10-solución-de-problemas)

---

## 1. Descripción general

El objetivo es obtener, para cada imagen, una máscara binaria que indique qué píxeles pertenecen a una manzana. Los métodos comparados son:

- Umbralización de Otsu
- Mean Shift
- Crecimiento de regiones
- K-means
- Watershed
- Mezcla de gaussianas (GMM)

Cada método se evalúa sobre varias configuraciones de preprocesado y sus hiperparámetros se optimizan con Optuna. La mejor configuración de cada método se valida finalmente sobre un conjunto de test que no se utiliza en ningún momento durante el ajuste.

## 2. Estructura del repositorio

```
.
├── auxiliar.py                  # Funciones compartidas: lectura de datos, k-fold, limpieza de máscara, CSV
├── metricas.py                  # Cálculo de las métricas de segmentación
├── modelo_otsu.py               # Un script por método (entrenamiento + búsqueda de parámetros)
├── modelo_meanshift.py
├── modelo_regiones.py
├── modelo_kmeans.py
├── modelo_watershed.py
├── modelo_gmm.py
├── preprocesado.ipynb           # Genera los datasets preprocesados (66 configuraciones)
├── test_por_imagen.ipynb        # Evalúa la mejor configuración de cada método en test, imagen a imagen
├── graficas_metricas.ipynb      # Figuras de métricas (matplotlib)
├── visualizacion_fiftyone.ipynb # Figuras con las máscaras superpuestas (FiftyOne)
├── requirements.txt
├── dataset_manzanas/            # Datos de desarrollo: imagenes/ y mascaras/ (100 imágenes)
├── manzanas_test_set/           # Datos de test externo: imagenes/ y mascaras/ (30 imágenes)
└── resultados/
    ├── <modelo>/                # pruebas.csv, resumen.csv y test.csv de cada método
    ├── test_por_imagen/         # Métricas por imagen y por manzana, y máscaras predichas
    └── figuras/                 # Figuras generadas (metricas/ y fiftyone/)
```

Las carpetas `dataset_preprocesado_grid/` y `dataset_preprocesado_test/` **no forman parte del repositorio**: se generan localmente con `preprocesado.ipynb` y ocupan mucho espacio (véase la sección 4).

## 3. Requisitos e instalación

Se ha probado con **Python 3.12**. Se recomienda utilizar un entorno virtual.

```bash
# Crear y activar el entorno virtual
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
.venv\Scripts\activate             # Windows (PowerShell o CMD)

# Instalar las dependencias
pip install -r requirements.txt
```

Notas sobre las dependencias:

- **OpenCV ≥ 4.11 es obligatorio**: `preprocesado.ipynb` utiliza `cv.IMREAD_COLOR_RGB`, que no existe en OpenCV 4.10 o anteriores.
- Se emplea `opencv-python-headless` porque FiftyOne ya lo instala como dependencia, y mantener a la vez `opencv-python` y `opencv-python-headless` provoca conflictos. El código no usa ventanas de OpenCV.
- FiftyOne necesita MongoDB. En macOS y Windows se instala automáticamente; para Ubuntu 24.04 véase la sección 10.

## 4. Ejecución

Todos los scripts y cuadernos deben ejecutarse **desde la raíz del repositorio**, ya que emplean rutas relativas (`./dataset_manzanas`, `./resultados`, etc.).

El repositorio incluye los datos originales y los resultados ya calculados, por lo que **no es necesario reentrenar** para obtener las figuras (pasos 4 y 5).

### Paso 1. Preprocesado (`preprocesado.ipynb`)

Ejecutar el cuaderno completo. Genera:

- `dataset_preprocesado_grid/`: 66 configuraciones (2 escalas × 11 filtros de ruido × 3 valores de gamma), cada una con un `.npy` por imagen (pila de 11 canales), `nombres.txt`, `split.npz` y `config.json`.
- `dataset_preprocesado_test/`: las mismas 66 configuraciones aplicadas a las 30 imágenes de test.

Los identificadores de configuración tienen la forma `e<escala>_<filtro>_g<gamma>`, por ejemplo `e1_mediana_k7_g0.7`.

> **Espacio en disco:** las imágenes son de 1280×720 y cada pila ocupa unos 10 MB a escala 1.0 (unos 2,5 MB a escala 0.5). El conjunto completo ronda los **50 GB**. Si el espacio es limitado, puede restringirse el bucle de la última celda del cuaderno a las configuraciones necesarias (por ejemplo, las seleccionadas como mejores en `resultados/<modelo>/resumen.csv`).

### Paso 2. Entrenamiento y búsqueda de parámetros (opcional)

Cada método dispone de su propio script:

```bash
python modelo_otsu.py
python modelo_meanshift.py
python modelo_regiones.py
python modelo_kmeans.py
python modelo_watershed.py
python modelo_gmm.py
```

Cada ejecución recorre todas las configuraciones de `dataset_preprocesado_grid/`, realiza 100 pruebas de Optuna por configuración con validación cruzada de 5 particiones y escribe en `resultados/<modelo>/`:

| Fichero | Contenido |
|---|---|
| `pruebas.csv` | Todas las pruebas realizadas (6600 filas por método) |
| `resumen.csv` | Mejor prueba de cada configuración de preprocesado, ordenada por F1 |
| `test.csv` | Resultado de la mejor configuración sobre el conjunto de test |

Por defecto se **reanuda**: las configuraciones que ya figuran en `pruebas.csv` se omiten. Para repetir el entrenamiento desde cero, eliminar `resultados/<modelo>/` o poner `REANUDAR = False` en el script correspondiente. Este es el paso más costoso y puede requerir muchas horas; GMM es el método más lento.

### Paso 3. Evaluación en test por imagen (`test_por_imagen.ipynb`)

Para cada método, el cuaderno toma la mejor configuración de `resultados/<modelo>/resumen.csv`, reajusta el modelo con todo el conjunto de desarrollo, predice las 30 imágenes de test y guarda:

- `resultados/test_por_imagen/<modelo>.csv` y `todos.csv`: métricas por imagen.
- `resultados/test_por_imagen/instancias_todos.csv` e `instancias_resumen.csv`: métricas por manzana.
- `resultados/test_por_imagen/mascaras/<modelo>/`: máscaras predichas.

Requiere las carpetas generadas en el paso 1 (al menos las configuraciones seleccionadas como mejores). Al ejecutarlo se **sobrescriben** los CSV y las máscaras anteriores.

### Paso 4. Gráficas de métricas (`graficas_metricas.ipynb`)

Lee los CSV de `resultados/` y guarda las figuras en `resultados/figuras/metricas/` en formato PNG y PDF. Detecta automáticamente el mejor método (mayor F1 medio en test) y lo resalta. No necesita las carpetas de preprocesado.

### Paso 5. Visualización con FiftyOne (`visualizacion_fiftyone.ipynb`)

Construye un dataset de FiftyOne con las 30 imágenes de test, las máscaras de referencia y las predicciones de los seis métodos, evalúa la detección manzana a manzana (IoU ≥ 0,5) y guarda las figuras en `resultados/figuras/fiftyone/` en formato PNG y JPG. No necesita las carpetas de preprocesado. El dataset `manzanas_test_vc` se recrea en cada ejecución y no es persistente.

### Orden recomendado

| Objetivo | Pasos |
|---|---|
| Regenerar solo las figuras | 4 y 5 |
| Recalcular la evaluación en test | 1 → 3 → 4 → 5 |
| Reproducir el estudio completo | 1 → 2 → 3 → 4 → 5 |

## 5. Metodología

**Datos.** 100 imágenes de desarrollo (`dataset_manzanas/`) y 30 imágenes de test externo (`manzanas_test_set/`). El test incluye dos tipos de huerto, de manzanas amarillas (16 imágenes) y rojas (14), que las figuras separan automáticamente a partir del tono medio de cada imagen.

**Preprocesado.** Para cada configuración se aplica, por este orden, reescalado (1.0 o 0.5), reducción de ruido (ninguno, gaussiano, mediana o bilateral, con distintos parámetros) y corrección gamma (0.7, 1.0 o 1.5). Cada imagen se convierte en una pila de 11 canales: `l`, `a`, `b` (Lab); `y`, `cr`, `cb` (YCrCb); `r` (RGB); `h`, `s` (HSV); `exg` (índice ExG) y `blob` (diferencia de gaussianas multiescala sobre `b*`, calibrada únicamente con desarrollo).

**Ajuste y selección.** Cada método se optimiza con Optuna (muestreador TPE, semilla 42), 100 pruebas por configuración de preprocesado, maximizando el F1. Cada prueba se puntúa con validación cruzada de 5 particiones sobre el conjunto de desarrollo (80 imágenes de ajuste y 20 de validación por partición). Para cada método se elige la configuración con mayor F1 medio en validación.

**Evaluación final.** El modelo seleccionado se reajusta con todo el conjunto de desarrollo y se evalúa una única vez sobre el test externo.

## 6. Métodos implementados

| Método | Fichero | Descripción | Parámetros optimizados |
|---|---|---|---|
| Otsu | `modelo_otsu.py` | Umbral global de Otsu sobre un único canal suavizado | canal, sigma, polaridad, desplazamiento del umbral |
| Mean Shift | `modelo_meanshift.py` | Búsqueda de modos en el histograma de color y etiquetado de cada modo como manzana o fondo | espacio de color, bins, sigma, fracción mínima |
| Crecimiento de regiones | `modelo_regiones.py` | Mapa de probabilidad p(manzana) con una gaussiana por clase y crecimiento de regiones desde semillas | espacio de color, sigma, umbral de semilla, umbral de región |
| K-means | `modelo_kmeans.py` | Agrupación de píxeles y asignación a cada cluster de su probabilidad de ser manzana | espacio de color, k, umbral |
| Watershed | `modelo_watershed.py` | Mapa de probabilidad, marcadores a partir de la transformada de distancia y `cv.watershed` | espacio de color, sigma, umbrales de primer plano y región, apertura, tamaño de marca |
| GMM | `modelo_gmm.py` | Mezcla de gaussianas ajustada con EM (implementación propia en NumPy) que estima p(manzana) | espacio de color, número de gaussianas, umbral |

Todos los métodos comparten la misma limpieza final de la máscara (apertura, cierre y filtrado de regiones por área y forma), definida en `auxiliar.py`.

## 7. Métricas

**Por píxel** (`metricas.py`): exactitud (accuracy), precisión, recall, especificidad, tasa de falsos positivos, IoU y F1. Dado que solo en torno al 2,7 % de los píxeles del test son manzana, la exactitud resulta poco informativa y el F1 es la métrica principal.

**Por manzana** (`test_por_imagen.ipynb`): se comparan las componentes conexas de la máscara predicha y de la referencia (área mínima de 100 píxeles) y se emparejan con IoU ≥ 0,5. Se calculan manzanas detectadas, perdidas y falsos positivos, junto con precisión, recall y F1 por instancia.

## 8. Resultados

F1 medio por píxel de la mejor configuración de cada método sobre las 30 imágenes de test (valores de los CSV incluidos en `resultados/test_por_imagen/`):

| Método | F1 en test |
|---|---|
| Crecimiento de regiones | 0,52 |
| GMM | 0,38 |
| Watershed | 0,32 |
| K-means | 0,29 |
| Mean Shift | 0,21 |
| Otsu | 0,12 |

El análisis completo está en los CSV de `resultados/` y en las figuras de `resultados/figuras/`.

## 9. Reproducibilidad

Los datos, las particiones y los muestreos utilizan una semilla fija (`SEMILLA = 42` en `auxiliar.py`). Aun así, al repetir la evaluación en otra máquina los resultados pueden no coincidir exactamente con los CSV incluidos:

- Crecimiento de regiones, Mean Shift y Otsu reproducen los valores publicados.
- Watershed difiere de forma mínima.
- K-means y GMM pueden variar ligeramente, porque inicializan con `cv.kmeans`, cuyo resultado depende de la versión de OpenCV y del entorno.

El orden entre métodos no se ve afectado por estas diferencias.

## 10. Solución de problemas

| Problema | Causa y solución |
|---|---|
| `AttributeError: ... IMREAD_COLOR_RGB` | OpenCV anterior a 4.11. Ejecutar `pip install -U "opencv-python-headless>=4.11"`. |
| `FileNotFoundError` con rutas `./dataset_...` | El cuaderno o script no se ejecuta desde la raíz del repositorio. |
| `FiftyOneConfigError: MongoDB could not be installed` | Ocurre en Ubuntu 24.04. Ejecutar `pip install fiftyone-db-ubuntu2204`. |
| Conflictos de OpenCV al importar `cv2` | Hay `opencv-python` y `opencv-python-headless` instalados a la vez. Desinstalar ambos y reinstalar solo `opencv-python-headless`. |
| No hay espacio en disco al preprocesar | Restringir el bucle de la última celda de `preprocesado.ipynb` a las configuraciones necesarias. |
