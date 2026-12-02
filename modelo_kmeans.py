import os
from functools import partial

import cv2 as cv
import numpy as np
import optuna
import pandas as pd

from auxiliar import (CANALES, FRAC_AJUSTE, GRUPOS, K_FOLDS, MAX_MUESTRAS,
                 N_HILOS_CV, PASO_MUESTREO, RUTA_MASCARAS, RUTA_TEST_MASCARAS,
                 SEMILLA, anadir_pruebas, binarizar_y_limpiar, cargar_datos,
                 cargar_pilas, configs_hechas, datos_config, evaluar,
                 folds_kfold, info_config, leer_dev_completo, leer_mascara,
                 leer_npy, leer_test, medias_metricas, mejores_por_config,
                 resumen_metricas, ruta_test, rutas_configs, seleccionar)

# AJUSTES
NOMBRE_MODELO = 'kmeans'
RUTA_GRID = './dataset_preprocesado_grid'
RUTA_RESULTADOS = './resultados'
RUTA_SALIDA = os.path.join(RUTA_RESULTADOS, NOMBRE_MODELO)
CSV_PRUEBAS = os.path.join(RUTA_SALIDA, 'pruebas.csv')
CSV_RESUMEN = os.path.join(RUTA_SALIDA, 'resumen.csv')
CSV_TEST = os.path.join(RUTA_SALIDA, 'test.csv')

METRICA = 'f1'             # métrica que se optimiza
REANUDAR = True            # reutiliza las configuraciones ya presentes
N_TRIALS = 100             # trials de Optuna por configuración de preprocesado

INTENTOS = 3
CRITERIOS = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 50, 0.1)
BLOQUE_PIXELES = 262_144

K_CANDIDATOS = (6, 12, 24, 48)     # clusters por imagen
LIMITES_UMBRAL = (0.25, 0.65)      # umbral sobre p(manzana)



# MODELO K-MEANS
def ajustar(muestra, es_manzana, espacio, k):
    """Entrena K-means y calcula p(manzana) de cada cluster."""
    X = np.ascontiguousarray(seleccionar(muestra, espacio), dtype=np.float32)
    k = int(min(k, len(np.unique(X, axis=0))))

    cv.setRNGSeed(SEMILLA)
    _, etiquetas, centros = cv.kmeans(
        X, k, None, CRITERIOS, INTENTOS, cv.KMEANS_PP_CENTERS)
    etiquetas = etiquetas.ravel()

    cuentas = np.bincount(etiquetas, minlength=k)
    manzanas = np.bincount(etiquetas, weights=es_manzana.astype(np.float64),
                           minlength=k)

    return centros.astype(np.float32), manzanas / np.maximum(cuentas, 1)


def asignar(img, espacio, centros):
    """Etiqueta (cluster más cercano) de cada píxel."""
    alto, ancho = img.shape[:2]
    X = seleccionar(img, espacio).reshape(-1, len(GRUPOS[espacio]))

    norma_c = (centros ** 2).sum(axis=1)
    etiquetas = np.empty(len(X), dtype=np.int32)
    for ini in range(0, len(X), BLOQUE_PIXELES):
        bloque = X[ini:ini + BLOQUE_PIXELES].astype(np.float32)
        distancias = norma_c - 2.0 * (bloque @ centros.T)
        etiquetas[ini:ini + BLOQUE_PIXELES] = distancias.argmin(axis=1)

    return etiquetas.reshape(alto, ancho)


def mapa_manzana(img, espacio, centros, p_manzana):
    """p(manzana) de cada píxel según el cluster al que se asigna."""
    etiquetas = asignar(img, espacio, centros)
    return p_manzana[etiquetas].astype(np.float32)


def segmentar(img, espacio, centros, p_manzana, umbral, escala):
    """Segmenta una imagen calculando etiquetas y binarizando."""
    return binarizar_y_limpiar(
        mapa_manzana(img, espacio, centros, p_manzana), umbral, escala)


def mapas_manzana(validacion, espacio, centros, p_manzana):
    """Sustituye cada imagen por su mapa p(manzana) cuantizado a uint8.

    Así todos los trials del mismo (fold, espacio, k) reutilizan el mapa y
    solo cambian el umbral. En uint8 el error máximo es 1/255, despreciable
    frente a los umbrales usados, y se evita guardar varios GB en float32.
    """
    return [(np.round(mapa_manzana(img, espacio, centros, p_manzana) * 255)
             .astype(np.uint8), ref)
            for img, ref in validacion]

# Búsqueda sobre una configuración de preprocesado
def parametros_trial(trial):
    """Espacio de búsqueda de Optuna para una configuración de preprocesado."""
    espacio = trial.suggest_categorical('espacio', list(GRUPOS))
    k = trial.suggest_categorical('k', list(K_CANDIDATOS))
    umbral = trial.suggest_float('umbral', *LIMITES_UMBRAL)
    return espacio, k, umbral


def _limitar(muestra, etiqueta, max_muestras=MAX_MUESTRAS, semilla=SEMILLA):
    """Submuestrea si se supera 'max_muestras' (igual que 'cargar_datos')."""
    if len(muestra) > max_muestras:
        rng = np.random.default_rng(semilla)
        sel = rng.choice(len(muestra), max_muestras, replace=False)
        muestra, etiqueta = muestra[sel], etiqueta[sel]
    return muestra, etiqueta


def cargar_dev(nombres, indices, ruta):
    """Carga cada imagen de dev una vez: pila+máscara y muestra de píxeles."""
    datos = {}
    for i in indices:
        pila = leer_npy(os.path.join(ruta, nombres[i] + '.npy'))
        ref = leer_mascara(os.path.join(RUTA_MASCARAS, nombres[i] + '.png'))
        if pila.shape[:2] != ref.shape:
            ref = cv.resize(ref, (pila.shape[1], pila.shape[0]),
                            interpolation=cv.INTER_NEAREST)
        pix = pila.reshape(-1, len(CANALES))
        datos[int(i)] = {
            'val': (pila, ref),
            'muestra': pix[::PASO_MUESTREO],
            'etiqueta': ref.ravel()[::PASO_MUESTREO] == 255,
        }
    return datos


def modelo_fold(fold, espacio, k_clusters, muestras, modelos):
    """K-means ajustado con el train de un fold, reutilizado desde cache."""
    clave = (fold, espacio, k_clusters)
    if clave not in modelos:
        muestra, etiqueta = muestras[fold]
        modelos[clave] = ajustar(muestra, etiqueta, espacio, k_clusters)
    return modelos[clave]


def mapas_de(fold, espacio, k_clusters, validacion, muestras, modelos,
             cache_mapas):
    """Mapas p(manzana) reutilizados entre trials del mismo fold/espacio/k."""
    clave = (fold, espacio, k_clusters)
    if clave not in cache_mapas:
        centros, p_manzana = modelo_fold(fold, espacio, k_clusters, muestras,
                                         modelos)
        cache_mapas[clave] = mapas_manzana(
            validacion[fold], espacio, centros, p_manzana)
    return cache_mapas[clave]


def objetivo(trial, k, validacion, escala, muestras, modelos, cache_mapas,
             base, filas):
    """Puntúa una configuración de Optuna con k-fold sobre dev."""
    espacio, k_clusters, umbral = parametros_trial(trial)
    medias_fold = []
    for fold in range(k):
        medias_fold.append(medias_metricas(evaluar(
            mapas_de(fold, espacio, k_clusters, validacion, muestras, modelos,
                     cache_mapas),
            lambda p: binarizar_y_limpiar(
                p.astype(np.float32) / 255.0, umbral, escala))))
    resumen = resumen_metricas(medias_fold)
    filas.append({**base, 'espacio': espacio, 'k': k_clusters,
                  'umbral': umbral, **resumen})
    return resumen[METRICA]


def probar_config(ruta, n_trials=N_TRIALS, k=K_FOLDS):
    """Optimiza K-means con k-fold sobre dev; devuelve un DataFrame."""
    cfg = datos_config(ruta)
    escala = cfg['escala']
    nombres, dev = leer_dev_completo(ruta)
    folds = folds_kfold(dev, k, FRAC_AJUSTE)
    datos = cargar_dev(nombres, dev, ruta)

    conjuntos_val = [set(int(i) for i in f) for f in folds]
    validacion = [[datos[int(i)]['val'] for i in f] for f in folds]
    muestras = []
    for excluidos in conjuntos_val:
        train = [datos[int(i)] for i in dev if int(i) not in excluidos]
        muestras.append(_limitar(
            np.concatenate([d['muestra'] for d in train]),
            np.concatenate([d['etiqueta'] for d in train])))

    val_medio = int(round(np.mean([len(f) for f in folds])))
    base = {**info_config(cfg),
            'n_ajuste': len(dev) - val_medio, 'n_validacion': val_medio}

    modelos = {}
    cache_mapas = {}
    filas = []

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    muestreo_inicial = 2 * len(GRUPOS) * len(K_CANDIDATOS)
    estudio = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(
            seed=SEMILLA, n_startup_trials=muestreo_inicial))
    estudio.optimize(
        partial(objetivo, k=k, validacion=validacion, escala=escala,
                muestras=muestras, modelos=modelos, cache_mapas=cache_mapas,
                base=base, filas=filas),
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
    """Reajusta con todo dev y evalúa en test los parámetros de 'fila'."""
    ruta = ruta_config(fila['config'])
    cfg = datos_config(ruta)
    escala = cfg['escala']
    nombres_dev, dev = leer_dev_completo(ruta)
    ruta_t = ruta_test(ruta)
    nombres_test, test = leer_test(ruta_t)
    muestra, es_manzana, _ = cargar_datos(nombres_dev, dev, [], ruta)
    datos_test = cargar_pilas(nombres_test, test, ruta_t,
                              ruta_mascaras=RUTA_TEST_MASCARAS)

    centros, p_manzana = ajustar(muestra, es_manzana, fila['espacio'],
                                 int(fila['k']))
    met = evaluar(datos_test, lambda img: segmentar(
        img, fila['espacio'], centros, p_manzana, fila['umbral'], escala))

    return {
        **info_config(cfg),
        'n_dev': len(dev),
        'n_test': len(test),
        'espacio': fila['espacio'],
        'k': int(fila['k']),
        'k_efectivo': int(len(centros)),
        'umbral': fila['umbral'],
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
