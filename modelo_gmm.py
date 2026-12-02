import os
from functools import partial

import cv2 as cv
import numpy as np
import optuna
import pandas as pd

from auxiliar import (CANALES, FRAC_AJUSTE, GRUPOS, K_FOLDS, N_HILOS_CV,
                 PASO_MUESTREO, RUTA_MASCARAS, RUTA_TEST_MASCARAS, SEMILLA,
                 anadir_pruebas, binarizar_y_limpiar, cargar_datos,
                 cargar_pilas, configs_hechas, datos_config, evaluar,
                 folds_kfold, info_config, leer_dev_completo, leer_mascara,
                 leer_npy, leer_test, medias_metricas, mejores_por_config,
                 resumen_metricas, ruta_test, rutas_configs, seleccionar)

# AJUSTES
NOMBRE_MODELO = 'gmm'
RUTA_GRID = './dataset_preprocesado_grid'
RUTA_RESULTADOS = './resultados'
RUTA_SALIDA = os.path.join(RUTA_RESULTADOS, NOMBRE_MODELO)
CSV_PRUEBAS = os.path.join(RUTA_SALIDA, 'pruebas.csv')
CSV_RESUMEN = os.path.join(RUTA_SALIDA, 'resumen.csv')
CSV_TEST = os.path.join(RUTA_SALIDA, 'test.csv')

METRICA = 'f1'             # métrica que se optimiza
REANUDAR = True            # reutiliza las configuraciones ya presentes
N_TRIALS = 100             # trials de Optuna por configuración de preprocesado

MAX_MUESTRAS_GMM = 60_000  
MAX_ITER_EM = 60           # iteraciones máximas de Expectation-Maximization
TOL_EM = 1e-4              # parada por mejora relativa de la log-verosimilitud
REG_COVAR = 1e-3           # regularización relativa de la diagonal de Sigma
BLOQUE_PIXELES = 131_072

K_CANDIDATOS = (12, 24, 48)        # gaussianas por imagen
LIMITES_UMBRAL = (0.25, 0.65)      # umbral sobre p(manzana)


# MODELO GMM
# Funciones numéricas
def _log_gaussiana(X, media, cov):
    """log N(x | media, cov) para cada fila de 'X'.

    Se trabaja en logaritmos porque la probabilidad de un píxel lejano puede
    ser tan pequeña que se redondearía a 0 y rompería el reparto de
    pertenencias. La fórmula es la de una gaussiana multivariante:

        log N(x) = -0.5 * (d*log(2*pi) + log|Sigma| + (x-mu)^T Sigma^-1 (x-mu))
    """
    d = X.shape[1]
    dif = X - media

    inv = np.linalg.inv(cov)
    # Distancia de Mahalanobis al cuadrado de cada píxel a la media.
    maha = np.sum((dif @ inv) * dif, axis=1)

    # log|Sigma|; con covarianzas regularizadas el determinante es positivo.
    logdet = np.log(np.linalg.det(cov))

    return -0.5 * (d * np.log(2.0 * np.pi) + logdet + maha)


def _log_suma_exp(a):
    """log(sum(exp(a))) por filas, sin desbordar.

    Restar el máximo de cada fila deja los exponentes en valores manejables.
    """
    maximo = np.max(a, axis=1, keepdims=True)
    suma = np.sum(np.exp(a - maximo), axis=1)
    return maximo[:, 0] + np.log(suma)


def _log_verosimilitud(X, medias, covs, pesos):
    """log(peso_j * N(x | media_j, cov_j)) para cada píxel y gaussiana."""
    logp = np.empty((len(X), len(pesos)), dtype=np.float64)
    for j in range(len(pesos)):
        logp[:, j] = np.log(pesos[j]) + _log_gaussiana(X, medias[j], covs[j])
    return logp


# Inicialización y algoritmo EM
def _inicializar(X, k):
    """Medias iniciales con K-means++ y una covarianza por grupo.

    Usar K-means++ solo hace que el EM parta de una 
    solución más estable y no cambia el algoritmo.
    """
    d = X.shape[1]
    criterios = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 50, 0.1)
    cv.setRNGSeed(SEMILLA)
    _, etiquetas, centros = cv.kmeans(
        np.ascontiguousarray(X, dtype=np.float32), k, None, criterios, 3,
        cv.KMEANS_PP_CENTERS)
    etiquetas = etiquetas.ravel()

    cov_global = np.cov(X, rowvar=False).reshape(d, d)
    reg = REG_COVAR * max(np.trace(cov_global) / d, 1.0)

    medias = centros.astype(np.float64)
    covs = np.empty((k, d, d), dtype=np.float64)
    pesos = np.zeros(k, dtype=np.float64)

    for j in range(k):
        Xj = X[etiquetas == j]
        if len(Xj) > d:
            covs[j] = np.cov(Xj, rowvar=False).reshape(d, d)
        else:
            covs[j] = cov_global
        covs[j] += reg * np.eye(d)
        pesos[j] = max(len(Xj), 1)

    return medias, covs, pesos / pesos.sum()


def ajustar(muestra, es_manzana, espacio, k):
    """Entrena el GMM con EM y calcula p(manzana) de cada gaussiana."""
    X = np.ascontiguousarray(seleccionar(muestra, espacio), dtype=np.float64)
    k = int(min(k, len(np.unique(X, axis=0))))
    n, d = X.shape
    rng = np.random.default_rng(SEMILLA)

    medias, covs, pesos = _inicializar(X, k)
    cov_global = np.cov(X, rowvar=False).reshape(d, d)
    reg = REG_COVAR * max(np.trace(cov_global) / d, 1.0)

    loglik_prev = -np.inf
    iteraciones = 0

    for iteraciones in range(1, MAX_ITER_EM + 1):
        # Paso E: probabilidad de cada gaussiana para cada píxel
        logp = _log_verosimilitud(X, medias, covs, pesos)
        log_norm = _log_suma_exp(logp)
        loglik = float(np.mean(log_norm))

        # Pertenencia normalizada: cada fila suma 1.
        resp = np.exp(logp - log_norm[:, None])

        # Paso M: actualizar pesos, medias y covarianzas 
        # nk[j] es la "cantidad de píxeles" que aporta la gaussiana j.
        nk = resp.sum(axis=0)
        pesos = nk / n

        medias = np.zeros((k, d), dtype=np.float64)
        covs = np.zeros((k, d, d), dtype=np.float64)

        for j in range(k):
            if nk[j] < 1e-6:
                # Gaussiana colapsada: se reinicia en un píxel al azar.
                medias[j] = X[rng.integers(n)]
                covs[j] = cov_global + reg * np.eye(d)
                pesos[j] = 1e-3
                continue

            # Media ponderada por la pertenencia de cada píxel.
            medias[j] = (resp[:, j:j + 1] * X).sum(axis=0) / nk[j]

            # Covarianza ponderada por la pertenencia de cada píxel.
            dif = X - medias[j]
            covs[j] = (resp[:, j:j + 1] * dif).T @ dif / nk[j]
            covs[j] += reg * np.eye(d)

        pesos = pesos / pesos.sum()

        # Parada: la log-verosimilitud ya no mejora
        if abs(loglik - loglik_prev) < TOL_EM * abs(loglik_prev):
            break
        loglik_prev = loglik

    # Pertenencia final con los parámetros ya actualizados.
    logp = _log_verosimilitud(X, medias, covs, pesos)
    resp = np.exp(logp - _log_suma_exp(logp)[:, None])
    nk = resp.sum(axis=0)

    p_manzana = np.zeros(k, dtype=np.float64)
    for j in range(k):
        if nk[j] > 0:
            p_manzana[j] = (resp[:, j] * es_manzana).sum() / nk[j]

    return {'medias': medias, 'covs': covs, 'pesos': pesos,
            'p_manzana': p_manzana, 'iteraciones': iteraciones}


# Predicción
def probabilidad_manzana(img, espacio, modelo):
    """p(manzana) por píxel combinando las pertenencias del GMM.

    Para cada píxel se calcula su pertenencia a cada gaussiana y se combina
    con la proporción de manzana que tenía esa gaussiana en el ajuste:

        p(manzana | x) = suma_j  P(gaussiana_j | x) * p_manzana_j
    """
    alto, ancho = img.shape[:2]
    X = seleccionar(img, espacio).reshape(-1, len(GRUPOS[espacio]))
    X = X.astype(np.float64)

    p = np.empty(len(X), dtype=np.float32)
    for ini in range(0, len(X), BLOQUE_PIXELES):
        bloque = X[ini:ini + BLOQUE_PIXELES]

        logp = _log_verosimilitud(bloque, modelo['medias'], modelo['covs'],
                                  modelo['pesos'])
        resp = np.exp(logp - _log_suma_exp(logp)[:, None])
        p[ini:ini + BLOQUE_PIXELES] = resp @ modelo['p_manzana']

    return p.reshape(alto, ancho)


def segmentar(img, espacio, modelo, umbral, escala):
    """Calcula p(manzana), la umbraliza y limpia la máscara."""
    return binarizar_y_limpiar(probabilidad_manzana(img, espacio, modelo),
                               umbral, escala)


def _mapa_uint8(img, espacio, modelo):
    """p(manzana) cuantizada a 0-255 para ahorrar memoria en la rejilla.

    Guardar todos los mapas en float32 ocuparía varios GB; en uint8 el error
    máximo es 1/255, despreciable frente a los umbrales usados.
    """
    p = probabilidad_manzana(img, espacio, modelo)
    return np.round(p * 255).astype(np.uint8)

# Búsqueda sobre una configuración de Preprocesado
def parametros_trial(trial):
    """Espacio de búsqueda de Optuna para una configuración de preprocesado."""
    espacio = trial.suggest_categorical('espacio', list(GRUPOS))
    k = trial.suggest_categorical('k', list(K_CANDIDATOS))
    umbral = trial.suggest_float('umbral', *LIMITES_UMBRAL)
    return espacio, k, umbral


def _limitar(muestra, etiqueta, max_muestras=MAX_MUESTRAS_GMM,
             semilla=SEMILLA):
    """Submuestrea si se supera 'max_muestras (igual que cargar_datos)."""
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
    """GMM ajustado con el train de un fold, reutilizado desde cache."""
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
        modelo = modelo_fold(fold, espacio, k_clusters, muestras, modelos)
        cache_mapas[clave] = [
            (_mapa_uint8(img, espacio, modelo), ref)
            for img, ref in validacion[fold]]
    return cache_mapas[clave]


def objetivo(trial, k, validacion, escala, muestras, modelos, cache_mapas,
             base, filas):
    """Puntúa una configuración de Optuna con k-fold sobre dev."""
    espacio, k_clusters, umbral = parametros_trial(trial)
    medias_fold = []
    iteraciones = []
    for fold in range(k):
        modelo = modelo_fold(fold, espacio, k_clusters, muestras, modelos)
        iteraciones.append(modelo['iteraciones'])
        medias_fold.append(medias_metricas(evaluar(
            mapas_de(fold, espacio, k_clusters, validacion, muestras, modelos,
                     cache_mapas),
            lambda p: binarizar_y_limpiar(
                p.astype(np.float32) / 255.0, umbral, escala))))
    resumen = resumen_metricas(medias_fold)
    filas.append({**base, 'espacio': espacio, 'k': k_clusters,
                  'umbral': umbral,
                  'iteraciones': int(round(np.mean(iteraciones))),
                  **resumen})
    return resumen[METRICA]


def probar_config(ruta, n_trials=N_TRIALS, k=K_FOLDS):
    """Optimiza el GMM con k-fold sobre dev; devuelve un DataFrame."""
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
    """Carpeta del grid cuyo config.json tiene ese id."""
    for ruta in rutas_configs(RUTA_GRID):
        if datos_config(ruta)['id'] == config_id:
            return ruta
    raise KeyError(f'No se encontró {config_id!r} en {RUTA_GRID}')


def evaluar_test(fila):
    """Reajusta con todo dev y evalúa en test los parámetros de fila."""
    ruta = ruta_config(fila['config'])
    cfg = datos_config(ruta)
    escala = cfg['escala']
    nombres_dev, dev = leer_dev_completo(ruta)
    ruta_t = ruta_test(ruta)
    nombres_test, test = leer_test(ruta_t)
    muestra, es_manzana, _ = cargar_datos(
        nombres_dev, dev, [], ruta, max_muestras=MAX_MUESTRAS_GMM)
    datos_test = cargar_pilas(nombres_test, test, ruta_t,
                              ruta_mascaras=RUTA_TEST_MASCARAS)

    modelo = ajustar(muestra, es_manzana, fila['espacio'], int(fila['k']))
    met = evaluar(datos_test, lambda img: segmentar(
        img, fila['espacio'], modelo, fila['umbral'], escala))

    return {
        **info_config(cfg),
        'n_dev': len(dev),
        'n_test': len(test),
        'espacio': fila['espacio'],
        'k': int(fila['k']),
        'umbral': fila['umbral'],
        'iteraciones': int(modelo['iteraciones']),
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
