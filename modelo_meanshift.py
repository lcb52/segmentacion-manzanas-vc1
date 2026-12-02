import os
from functools import partial

import cv2 as cv
import numpy as np
import optuna
import pandas as pd

from auxiliar import (CANALES, FRAC_AJUSTE, GRUPOS, K_FOLDS, N_HILOS_CV,
                 RUTA_TEST_MASCARAS, SEMILLA, anadir_pruebas, cargar_datos,
                 cargar_pilas, configs_hechas, datos_config, folds_kfold,
                 info_config, leer_dev_completo, leer_test, limpiar,
                 medias_metricas, mejores_por_config, resumen_metricas,
                 ruta_test, rutas_configs)
from metricas import calcular_metricas

# AJUSTES
NOMBRE_MODELO = 'mean_shift'
RUTA_GRID = './dataset_preprocesado_grid'
RUTA_RESULTADOS = './resultados'
RUTA_SALIDA = os.path.join(RUTA_RESULTADOS, NOMBRE_MODELO)
CSV_PRUEBAS = os.path.join(RUTA_SALIDA, 'pruebas.csv')
CSV_RESUMEN = os.path.join(RUTA_SALIDA, 'resumen.csv')
CSV_TEST = os.path.join(RUTA_SALIDA, 'test.csv')

METRICA = 'f1'             # métrica que se optimiza
REANUDAR = True            # reutiliza las configuraciones ya presentes
N_TRIALS = 100             # trials de Optuna por configuración de preprocesado

# Grupos de 2 o 3 canales (el histograma crece como bins^n_canales)
ESPACIOS = tuple(g for g, cs in GRUPOS.items() if len(cs) <= 3)
BINS = (8, 16, 24, 32)     # ancho de banda
SIGMAS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)   # suavizado del histograma
FRAC_MIN_MIN = 0.05        # fracción mínima de manzana para etiquetar un modo
FRAC_MIN_MAX = 0.50


# MEAN SHIFT
def indices_bins(bloque, cols, bins):
    """Índice aplanado de cada píxel en el histograma de cols."""
    indice = None
    for c in cols:
        canal = np.take(bloque, c, axis=-1)
        q = np.minimum((canal.astype(np.int32) * bins) // 256, bins - 1)
        indice = q if indice is None else indice * bins + q
    return indice

def nucleo(sigma):
    """Kernel gaussiano 1D normalizado."""
    radio = max(1, int(3 * sigma))
    x = np.arange(-radio, radio + 1)
    k = np.exp(-x * x / (2.0 * sigma * sigma))
    return k / k.sum()

def convolucion_eje(densidad, kernel, eje):
    """Convolución 1D a lo largo de un eje (bordes replicados)."""
    radio = len(kernel) // 2
    n = densidad.shape[eje]
    posiciones = np.arange(n)
    salida = np.zeros_like(densidad)
    for i, peso in enumerate(kernel):
        # np.take repite el borde porque las posiciones se recortan a [0, n-1]
        indices = np.clip(posiciones + i - radio, 0, n - 1)
        salida += peso * np.take(densidad, indices, axis=eje)
    return salida

def suavizar_histograma(densidad, sigma):
    """Aplica el kernel gaussiano de forma separable a un histograma n-D."""
    kernel = nucleo(sigma)
    for eje in range(len(densidad.shape)):
        densidad = convolucion_eje(densidad, kernel, eje)
    return densidad

def desplazar(densidad, eje, paso):
    """Desplaza un eje, repitiendo el valor del borde en los extremos."""
    n = densidad.shape[eje]
    indices = np.clip(np.arange(n) + paso, 0, n - 1)
    return np.take(densidad, indices, axis=eje)

def separado(coords, modos, salto):
    """Comprueba que 'coords' está lejos de todos los modos ya elegidos."""
    return all(max(abs(coords[k] - m[k]) for k in range(len(coords))) > salto
               for m in modos)

def buscar_modos(densidad, salto):
    """Máximos locales de la densidad, fusionando los que están cerca."""
    # 'vecinos' guarda, en cada celda, el mayor valor de su entorno (3x3 o 3x3x3)
    vecinos = densidad.copy()
    for eje in range(len(densidad.shape)):
        a = desplazar(vecinos, eje, -1)
        b = desplazar(vecinos, eje, 1)
        vecinos = np.maximum(vecinos, np.maximum(a, b))

    # los máximos son las celdas con densidad > 0 que igualan a su entorno
    candidatos = np.argwhere((densidad == vecinos) & (densidad > 0))
    valores = densidad[tuple(candidatos.T)]
    candidatos = candidatos[np.argsort(-valores, kind='stable')]

    modos = []
    for m in candidatos:
        if separado(m, modos, salto):
            modos.append(m)

    # si no hay dos modos, se buscan también celdas de menor densidad
    if len(modos) < 2:
        plana = densidad.ravel()
        for celda in np.argsort(-plana, kind='stable'):
            if plana[celda] <= 0:
                break
            coords = np.unravel_index(celda, densidad.shape)
            if separado(coords, modos, salto):
                modos.append(coords)
            if len(modos) >= 2:
                break
    return np.array(modos, dtype=np.float64)

def ajustar(muestra, etiquetas, cols, bins, sigma):
    """Ajusta los modos y devuelve su reparto de celdas y de etiquetas."""
    indice = indices_bins(muestra, cols, bins)
    n_celdas = bins ** len(cols)
    total = np.bincount(indice, minlength=n_celdas).astype(np.float64)
    manzana = np.bincount(indice[etiquetas],
                          minlength=n_celdas).astype(np.float64)

    densidad = suavizar_histograma(total.reshape((bins,) * len(cols)), sigma)
    modos = buscar_modos(densidad, max(1, bins // 8))

    rejilla = np.indices((bins,) * len(cols)).reshape(len(cols), -1).T
    distancias = ((rejilla[:, None, :] - modos[None, :, :]) ** 2).sum(-1)
    asignacion = distancias.argmin(axis=1)

    total_modos = np.bincount(asignacion, weights=total,
                              minlength=len(modos))
    manzana_modos = np.bincount(asignacion, weights=manzana,
                                minlength=len(modos))
    return asignacion, total_modos, manzana_modos

def tabla_etiquetas(total_modos, manzana_modos, frac_min):
    """Etiqueta cada modo como manzana (1) o fondo (0)."""
    fraccion = manzana_modos / np.maximum(total_modos, 1.0)
    return (fraccion >= frac_min).astype(np.uint8)

def predecir(bloque, cols, bins, tabla, escala):
    """Máscara de la imagen según la etiqueta del modo de cada píxel."""
    indice = indices_bins(bloque, cols, bins)
    pred = tabla[indice]
    return limpiar((pred * 255).astype(np.uint8), escala)

# BÚSQUEDA SOBRE UNA CONFIGURACIÓN DE PREPROCESADO
def parametros_trial(trial):
    """Espacio de búsqueda de Optuna para una configuración de preprocesado."""
    espacio = trial.suggest_categorical('espacio', list(ESPACIOS))
    bins = trial.suggest_categorical('bins', list(BINS))
    sigma = trial.suggest_categorical('sigma', list(SIGMAS))
    frac_min = trial.suggest_float('frac_min', FRAC_MIN_MIN, FRAC_MIN_MAX)
    return espacio, bins, sigma, frac_min

def modelo_fold(fold, cols, bins, sigma, pliegues, cache):
    """Modos ajustados con el train de un fold, reutilizados desde cache."""
    clave = (fold, tuple(cols), bins, sigma)
    if clave not in cache:
        muestra, etiquetas, _ = pliegues[fold]
        cache[clave] = ajustar(muestra, etiquetas, cols, bins, sigma)
    return cache[clave]

def objetivo(trial, pliegues, escala, base, cache, filas):
    """Puntúa una configuración de Optuna con k-fold sobre dev."""
    espacio, bins, sigma, frac_min = parametros_trial(trial)
    cols = [CANALES.index(c) for c in GRUPOS[espacio]]
    medias_fold = []
    for fold in range(len(pliegues)):
        asignacion, total_modos, manzana_modos = modelo_fold(
            fold, cols, bins, sigma, pliegues, cache)
        tabla = tabla_etiquetas(total_modos, manzana_modos, frac_min)[
            asignacion]
        met_fold = []
        for pila, ref in pliegues[fold][2]:
            met_fold.append(calcular_metricas(
                ref, predecir(pila, cols, bins, tabla, escala)))
        medias_fold.append(medias_metricas(met_fold))
    resumen = resumen_metricas(medias_fold)
    fila = base.copy()
    fila['espacio'] = espacio
    fila['bins'] = bins
    fila['sigma'] = sigma
    fila['frac_min'] = frac_min
    fila.update(resumen)
    filas.append(fila)
    return resumen[METRICA]

def probar_config(ruta, n_trials=N_TRIALS, k=K_FOLDS):
    """Optimiza Mean Shift con k-fold sobre dev."""
    cfg = datos_config(ruta)
    escala = cfg['escala']
    nombres, dev = leer_dev_completo(ruta)

    folds = folds_kfold(dev, k, FRAC_AJUSTE)
    pliegues = []
    for f in folds:
        excluidos = set(int(i) for i in f)
        ajuste = [i for i in dev if int(i) not in excluidos]
        muestra, etiquetas, validacion = cargar_datos(
            nombres, ajuste, f, ruta)
        pliegues.append((muestra, etiquetas, validacion))

    val_medio = int(round(np.mean([len(f) for f in folds])))
    base = info_config(cfg).copy()
    base['n_ajuste'] = len(dev) - val_medio
    base['n_validacion'] = val_medio

    filas = []
    cache = {}

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    muestreo_inicial = 2 * len(ESPACIOS) * len(BINS)
    estudio = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=SEMILLA,
                                           n_startup_trials=muestreo_inicial))
    estudio.optimize(partial(objetivo, pliegues=pliegues, escala=escala,
                             base=base, cache=cache, filas=filas),
                     n_trials=n_trials)
    return pd.DataFrame(filas)

# EVALUACIÓN FINAL EN TEST
def ruta_config(config_id):
    """Carpeta del grid cuyo config.json tiene ese id."""
    for ruta in rutas_configs(RUTA_GRID):
        if datos_config(ruta)['id'] == config_id:
            return ruta

def evaluar_test(fila):
    """Ajusta con todo dev y evalúa en test los parámetros de fila."""
    ruta = ruta_config(fila['config'])
    cfg = datos_config(ruta)
    escala = cfg['escala']
    nombres_dev, dev = leer_dev_completo(ruta)
    ruta_t = ruta_test(ruta)
    nombres_test, test = leer_test(ruta_t)
    muestra, etiquetas, _ = cargar_datos(nombres_dev, dev, [], ruta)
    validacion = cargar_pilas(nombres_test, test, ruta_t,
                              ruta_mascaras=RUTA_TEST_MASCARAS)

    cols = [CANALES.index(c) for c in GRUPOS[fila['espacio']]]
    bins = int(fila['bins'])
    asignacion, total_modos, manzana_modos = ajustar(
        muestra, etiquetas, cols, bins, float(fila['sigma']))
    tabla = tabla_etiquetas(total_modos, manzana_modos, fila['frac_min'])[
        asignacion]

    met = []
    for pila, ref in validacion:
        met.append(calcular_metricas(
            ref, predecir(pila, cols, bins, tabla, escala)))

    resultado = info_config(cfg).copy()
    resultado['n_dev'] = len(dev)
    resultado['n_test'] = len(test)
    resultado['espacio'] = fila['espacio']
    resultado['bins'] = bins
    resultado['sigma'] = fila['sigma']
    resultado['frac_min'] = fila['frac_min']
    resultado.update(medias_metricas(met))
    return resultado

# EJECUCIÓN
def main(reanudar=REANUDAR, n_trials=N_TRIALS):
    cv.setNumThreads(N_HILOS_CV)
    os.makedirs(RUTA_SALIDA, exist_ok=True)
    hechas = configs_hechas(CSV_PRUEBAS, reanudar)

    for ruta in rutas_configs(RUTA_GRID):
        nombre = os.path.basename(ruta)
        if nombre in hechas:
            continue
        anadir_pruebas(probar_config(ruta, n_trials), CSV_PRUEBAS)
        print(nombre)

    if not os.path.exists(CSV_PRUEBAS):
        print('No hay resultados.')
        return

    mejores = mejores_por_config(pd.read_csv(CSV_PRUEBAS), METRICA)
    mejores.to_csv(CSV_RESUMEN, index=False)
    print(f'\nGuardado: {CSV_PRUEBAS} y {CSV_RESUMEN}')
    print(mejores.head(10).to_string())

    mejor = mejores.iloc[0]
    print('\nMejor configuración (dev):')
    print(mejor.to_string())

    resultado_test = evaluar_test(mejor)
    pd.DataFrame([resultado_test]).to_csv(CSV_TEST, index=False)
    print(f'Guardado: {CSV_TEST}')
    print('\nResultado en test:')
    print(resultado_test)

if __name__ == '__main__':
    main(REANUDAR)
