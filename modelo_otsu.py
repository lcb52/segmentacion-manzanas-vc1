import os
from functools import partial

import cv2 as cv
import numpy as np
import optuna
import pandas as pd

from auxiliar import (CANALES, FRAC_AJUSTE, K_FOLDS, MAX_MUESTRAS, N_HILOS_CV,
                 PASO_MUESTREO, RUTA_TEST_MASCARAS, SEMILLA, anadir_pruebas,
                 canal, cargar_pilas, configs_hechas, datos_config, evaluar,
                 folds_kfold, info_config, leer_dev_completo, leer_test,
                 limpiar, medias_metricas, mejores_por_config,
                 resumen_metricas, ruta_test, rutas_configs)


# AJUSTES
NOMBRE_MODELO = 'otsu'
RUTA_GRID = './dataset_preprocesado_grid'
RUTA_RESULTADOS = './resultados'
RUTA_SALIDA = os.path.join(RUTA_RESULTADOS, NOMBRE_MODELO)
CSV_PRUEBAS = os.path.join(RUTA_SALIDA, 'pruebas.csv')
CSV_RESUMEN = os.path.join(RUTA_SALIDA, 'resumen.csv')
CSV_TEST = os.path.join(RUTA_SALIDA, 'test.csv')

METRICA = 'f1'             # métrica que se optimiza
REANUDAR = True            # reutiliza las configuraciones ya presentes
N_TRIALS = 100             # trials de Optuna por configuración de preprocesado

SIGMA_MAX = 3.0            # suavizado máximo (se multiplica por la escala)
OFFSET_MIN = -10.0         # desplazamiento mínimo del umbral (0-255)
OFFSET_MAX = 80.0          # desplazamiento máximo del umbral (0-255)
POLARIDADES = ('claro', 'oscuro')   # ¿la manzana es más clara u oscura?


# MODELO DE OTSU
def suavizar(imagen, sigma, escala):
    """Aplica un desenfoque gaussiano si 'sigma' > 0."""
    return cv.GaussianBlur(imagen, (0, 0), sigma * escala) if sigma > 0 else imagen


def umbral_otsu(imagen):
    """Umbral de Otsu de una imagen de un solo canal (uint8)."""
    umbral, _ = cv.threshold(imagen, 0, 255,
                             cv.THRESH_BINARY + cv.THRESH_OTSU)
    return float(umbral)


def _submuestrear(valores, max_muestras=MAX_MUESTRAS, semilla=SEMILLA):
    """Submuestrea los píxeles si se supera 'max_muestras'."""
    if len(valores) > max_muestras:
        rng = np.random.default_rng(semilla)
        valores = rng.choice(valores, max_muestras, replace=False)
    return valores


def umbral_pixeles(valores):
    """Umbral de Otsu a partir de una muestra de píxeles."""
    return umbral_otsu(_submuestrear(valores).reshape(-1, 1))


def umbral_global(pilas, nombre, sigma, escala):
    """Umbral de Otsu estimado sobre un conjunto de imágenes."""
    valores = np.concatenate([
        suavizar(canal(pila, nombre), sigma, escala).ravel()[::PASO_MUESTREO]
        for pila, _ in pilas])
    return umbral_pixeles(valores)


def binarizar(imagen, umbral, polaridad, escala):
    """Binariza un canal con el umbral dado y limpia la máscara."""
    lado = imagen >= umbral if polaridad == 'claro' else imagen <= umbral
    return limpiar(np.where(lado, 255, 0).astype(np.uint8), escala)


# Búsqueda sobre una configuración de preprocesado
def parametros_trial(trial):
    """Espacio de búsqueda de Optuna para una configuración de preprocesado."""
    nombre = trial.suggest_categorical('canal', list(CANALES))
    sigma = trial.suggest_float('sigma', 0.0, SIGMA_MAX)
    polaridad = trial.suggest_categorical('polaridad', POLARIDADES)
    offset = trial.suggest_float('offset', OFFSET_MIN, OFFSET_MAX)
    return nombre, sigma, polaridad, offset


def imagenes_canal(nombre, sigma, datos, escala, cache_canal):
    """Canal suavizado de todas las imágenes de dev (se calcula una vez)."""
    clave = (nombre, sigma)
    if clave not in cache_canal:
        cache_canal[clave] = [suavizar(canal(pila, nombre), sigma, escala)
                              for pila, _ in datos]
    return cache_canal[clave]


def umbral_fold(fold, nombre, sigma, datos, escala, train_pos, cache_canal,
                cache_umbral):
    """Umbral de Otsu estimado con las imágenes de ajuste de un fold."""
    clave = (fold, nombre, sigma)
    if clave not in cache_umbral:
        imgs = imagenes_canal(nombre, sigma, datos, escala, cache_canal)
        valores = np.concatenate(
            [imgs[p].ravel()[::PASO_MUESTREO] for p in train_pos[fold]])
        cache_umbral[clave] = umbral_pixeles(valores)
    return cache_umbral[clave]


def objetivo(trial, k, datos, val_pos, train_pos, escala, cache_canal,
             cache_umbral, base, filas):
    """Puntúa una configuración de Optuna con k-fold sobre dev."""
    nombre, sigma, polaridad, offset = parametros_trial(trial)
    imgs = imagenes_canal(nombre, sigma, datos, escala, cache_canal)
    medias_fold = []
    for fold in range(k):
        umbral = umbral_fold(fold, nombre, sigma, datos, escala, train_pos,
                             cache_canal, cache_umbral) + offset
        pares = [(imgs[p], datos[p][1]) for p in val_pos[fold]]
        medias_fold.append(medias_metricas(evaluar(
            pares, lambda im: binarizar(im, umbral, polaridad, escala))))
    resumen = resumen_metricas(medias_fold)
    filas.append({**base, 'canal': nombre, 'sigma': sigma,
                  'polaridad': polaridad, 'offset': offset, **resumen})
    return resumen[METRICA]


def probar_config(ruta, n_trials=N_TRIALS, k=K_FOLDS):
    """Optimiza los parámetros de Otsu con k-fold sobre dev."""
    cfg = datos_config(ruta)
    escala = cfg['escala']
    nombres, dev = leer_dev_completo(ruta)
    datos = cargar_pilas(nombres, dev, ruta)

    pos = {int(i): p for p, i in enumerate(dev)}
    folds = folds_kfold(dev, k, FRAC_AJUSTE)
    val_pos = [[pos[int(i)] for i in f] for f in folds]
    train_pos = []
    for f in folds:
        excluidos = set(int(i) for i in f)
        train_pos.append([pos[int(i)] for i in dev if int(i) not in excluidos])

    val_medio = int(round(np.mean([len(f) for f in folds])))
    base = {**info_config(cfg),
            'n_ajuste': len(dev) - val_medio, 'n_validacion': val_medio}

    cache_canal = {}
    cache_umbral = {}
    filas = []

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    muestreo_inicial = 2 * len(CANALES) * len(POLARIDADES)
    estudio = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=SEMILLA,
                                           n_startup_trials=muestreo_inicial))
    estudio.optimize(
        partial(objetivo, k=k, datos=datos, val_pos=val_pos,
                train_pos=train_pos, escala=escala, cache_canal=cache_canal,
                cache_umbral=cache_umbral, base=base, filas=filas),
        n_trials=n_trials)
    return pd.DataFrame(filas)


# Evaluación Final en Test
def ruta_config(config_id):
    """Carpeta del grid cuyo 'config.json' tiene ese 'id'."""
    for ruta in rutas_configs(RUTA_GRID):
        if datos_config(ruta)['id'] == config_id:
            return ruta
    raise KeyError(f'No se encontró {config_id!r} en {RUTA_GRID}')


def evaluar_test(fila):
    """Estima el umbral con todo dev y evalúa en test los parámetros de 'fila'."""
    ruta = ruta_config(fila['config'])
    cfg = datos_config(ruta)
    escala = cfg['escala']
    nombres_dev, dev = leer_dev_completo(ruta)
    ruta_t = ruta_test(ruta)
    nombres_test, test = leer_test(ruta_t)
    datos_dev = cargar_pilas(nombres_dev, dev, ruta)
    datos_test = cargar_pilas(nombres_test, test, ruta_t,
                              ruta_mascaras=RUTA_TEST_MASCARAS)

    umbral = umbral_global(datos_dev, fila['canal'], fila['sigma'], escala)
    umbral += fila['offset']
    pares = [(suavizar(canal(pila, fila['canal']), fila['sigma'], escala), ref)
             for pila, ref in datos_test]
    met = evaluar(pares, lambda im: binarizar(
        im, umbral, fila['polaridad'], escala))

    return {
        **info_config(cfg),
        'n_dev': len(dev),
        'n_test': len(test),
        'canal': fila['canal'],
        'sigma': fila['sigma'],
        'polaridad': fila['polaridad'],
        'offset': fila['offset'],
        **medias_metricas(met),
    }


# Ejecución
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
