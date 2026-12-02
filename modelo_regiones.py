import os
from functools import partial

import cv2 as cv
import numpy as np
import optuna
import pandas as pd

from auxiliar import (CANALES, FRAC_AJUSTE, GRUPOS, K_FOLDS, MAX_MUESTRAS,
                 N_HILOS_CV, PASO_MUESTREO, RUTA_MASCARAS, RUTA_TEST_MASCARAS,
                 SEMILLA, anadir_pruebas, cargar_datos, cargar_pilas,
                 configs_hechas, datos_config, evaluar, folds_kfold,
                 info_config, leer_dev_completo, leer_mascara, leer_npy,
                 leer_test, limpiar, medias_metricas, mejores_por_config,
                 resumen_metricas, ruta_test, rutas_configs, seleccionar)


# AJUSTES
NOMBRE_MODELO = 'regiones'
RUTA_GRID = './dataset_preprocesado_grid'
RUTA_RESULTADOS = './resultados'
RUTA_SALIDA = os.path.join(RUTA_RESULTADOS, NOMBRE_MODELO)
CSV_PRUEBAS = os.path.join(RUTA_SALIDA, 'pruebas.csv')
CSV_RESUMEN = os.path.join(RUTA_SALIDA, 'resumen.csv')
CSV_TEST = os.path.join(RUTA_SALIDA, 'test.csv')

METRICA = 'f1'             # métrica que se optimiza
REANUDAR = True            # reutiliza las configuraciones ya presentes
N_TRIALS = 100             # trials de Optuna por configuración de preprocesado

REGULARIZACION = 1.0                # se suma a la diagonal de la covarianza
SIGMAS_SUAVIZADO = (0.0, 1.5)       # candidatos (se multiplican por escala)
LIMITES_SEMILLA = (0.6, 0.97)       # rango continuo de t_semilla
LIMITES_REGION = (0.3, 0.6)         # rango continuo de t_region (<= t_semilla)

# MODELO DE COLOR
def _gaussiana(x, prior):
    """Parámetros de una gaussiana: media, covarianza inversa, logdet, prior."""
    cov = np.cov(x.T).reshape(x.shape[1], x.shape[1])
    cov = cov + REGULARIZACION * np.eye(x.shape[1])
    return (x.mean(axis=0), np.linalg.inv(cov),
            np.linalg.slogdet(cov)[1], np.log(prior))

def _log_verosimilitud(x, mu, inv, logdet, log_prior):
    d = x - mu
    maha = np.sum(d * (d @ inv), axis=1)
    return -0.5 * (maha + logdet) + log_prior

def ajustar(muestra, es_manzana):
    """Ajusta una gaussiana por clase con los píxeles muestreados."""
    x = muestra.astype(np.float64)
    p = float(np.clip(es_manzana.mean(), 1e-6, 1 - 1e-6))
    return {'manzana': _gaussiana(x[es_manzana], p),
            'fondo': _gaussiana(x[~es_manzana], 1 - p)}

def probabilidad(img, modelo, sigma=0.0):
    """Mapa p(manzana) en [0, 1] de una imagen con los canales ya elegidos."""
    alto, ancho, c = img.shape
    x = img.reshape(-1, c).astype(np.float64)
    mu_m, inv_m, logdet_m, log_prior_m = modelo['manzana']
    mu_f, inv_f, logdet_f, log_prior_f = modelo['fondo']
    llr = (_log_verosimilitud(x, mu_m, inv_m, logdet_m, log_prior_m)
           - _log_verosimilitud(x, mu_f, inv_f, logdet_f, log_prior_f))
    p = (1.0 / (1.0 + np.exp(-np.clip(llr, -30, 30)))).astype(np.float32)
    p = p.reshape(alto, ancho)
    return cv.GaussianBlur(p, (0, 0), sigma) if sigma > 0 else p

# CRECIMIENTO DE REGIONES
def crecer_regiones(p, t_semilla, t_region):
    """Regiones conectadas con p >= t_region que contienen alguna semilla."""
    region = (p >= t_region).astype(np.uint8)
    _, etiquetas = cv.connectedComponents(region, connectivity=8)
    con_semilla = np.unique(etiquetas[p >= t_semilla])
    con_semilla = con_semilla[con_semilla > 0]
    return np.where(np.isin(etiquetas, con_semilla), 255, 0).astype(np.uint8)

def segmentar(p, t_semilla, t_region, escala):
    """Mapa de probabilidad -> máscara final (255 = manzana)."""
    return limpiar(crecer_regiones(p, t_semilla, t_region), escala)

def mapas_probabilidad(validacion, grupo, modelo, sigma):
    """Sustituye cada imagen de validación por su mapa de probabilidad.

    Se calcula una sola vez y se reutiliza para todos los umbrales.
    """
    return [(probabilidad(seleccionar(img, grupo), modelo, sigma), ref)
            for img, ref in validacion]


# BÚSQUEDA SOBRE UNA CONFIGURACIÓN DE PREPROCESADO
def parametros_trial(trial):
    """Espacio de búsqueda de Optuna para una configuración de preprocesado."""
    grupo = trial.suggest_categorical('espacio', list(GRUPOS))
    sigma = trial.suggest_categorical('sigma', SIGMAS_SUAVIZADO)
    t_semilla = trial.suggest_float('t_semilla', LIMITES_SEMILLA[0],
                                    LIMITES_SEMILLA[1])
    t_region = trial.suggest_float('t_region', LIMITES_REGION[0], t_semilla)
    return grupo, sigma, t_semilla, t_region

def _limitar(muestra, etiqueta, max_muestras=MAX_MUESTRAS, semilla=SEMILLA):
    """Submuestrea si se supera max_muestras."""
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

def modelo_fold(fold, grupo, muestras, modelos):
    """Gaussiana ajustada con el train de un fold, reutilizada desde cache."""
    clave = (fold, grupo)
    if clave not in modelos:
        muestra, etiqueta = muestras[fold]
        modelos[clave] = ajustar(seleccionar(muestra, grupo), etiqueta)
    return modelos[clave]

def mapas_de(fold, grupo, sigma, validacion, escala, cache_mapas, muestras,
             modelos):
    """Mapas p(manzana) reutilizados entre trials del mismo fold/grupo/sigma."""
    clave = (fold, grupo, sigma)
    if clave not in cache_mapas:
        cache_mapas[clave] = mapas_probabilidad(
            validacion[fold], grupo,
            modelo_fold(fold, grupo, muestras, modelos), sigma * escala)
    return cache_mapas[clave]

def objetivo(trial, k, validacion, escala, muestras, modelos, cache_mapas,
             base, filas):
    """Puntúa una configuración de Optuna con k-fold sobre dev."""
    grupo, sigma, t_semilla, t_region = parametros_trial(trial)
    medias_fold = []
    for fold in range(k):
        medias_fold.append(medias_metricas(
            evaluar(mapas_de(fold, grupo, sigma, validacion, escala,
                             cache_mapas, muestras, modelos),
                    lambda p: segmentar(p, t_semilla, t_region, escala))))
    resumen = resumen_metricas(medias_fold)
    fila = base.copy()
    fila['espacio'] = grupo
    fila['sigma'] = sigma
    fila['t_semilla'] = t_semilla
    fila['t_region'] = t_region
    fila.update(resumen)
    filas.append(fila)
    return resumen[METRICA]

def probar_config(ruta, n_trials=N_TRIALS, k=K_FOLDS):
    """Optimiza con Optuna usando k-fold sobre dev; devuelve un DataFrame."""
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
    base = info_config(cfg).copy()
    base['n_ajuste'] = len(dev) - val_medio
    base['n_validacion'] = val_medio

    modelos = {}
    cache_mapas = {}
    filas = []

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    estudio = optuna.create_study(
        direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEMILLA))
    estudio.optimize(partial(objetivo, k=k, validacion=validacion, escala=escala,
                             muestras=muestras, modelos=modelos,
                             cache_mapas=cache_mapas, base=base, filas=filas),
                     n_trials=n_trials)
    return pd.DataFrame(filas)


# EVALUACIÓN FINAL EN TEST
def ruta_config(config_id):
    """Carpeta del grid cuyo config.json tiene ese id."""
    for ruta in rutas_configs(RUTA_GRID):
        if datos_config(ruta)['id'] == config_id:
            return ruta

def evaluar_test(fila):
    """Reajusta con todo dev y evalúa en test los parámetros de ``fila``."""
    ruta = ruta_config(fila['config'])
    cfg = datos_config(ruta)
    escala = cfg['escala']
    nombres_dev, dev = leer_dev_completo(ruta)
    ruta_t = ruta_test(ruta)
    nombres_test, test = leer_test(ruta_t)
    muestra, es_manzana, _ = cargar_datos(nombres_dev, dev, [], ruta)
    datos_test = cargar_pilas(nombres_test, test, ruta_t,
                              ruta_mascaras=RUTA_TEST_MASCARAS)

    modelo = ajustar(seleccionar(muestra, fila['espacio']), es_manzana)
    mapas = mapas_probabilidad(datos_test, fila['espacio'], modelo,
                               fila['sigma'] * escala)
    met = evaluar(mapas, lambda p: segmentar(
        p, fila['t_semilla'], fila['t_region'], escala))

    resultado = info_config(cfg).copy()
    resultado['n_dev'] = len(dev)
    resultado['n_test'] = len(test)
    resultado['espacio'] = fila['espacio']
    resultado['sigma'] = fila['sigma']
    resultado['t_semilla'] = fila['t_semilla']
    resultado['t_region'] = fila['t_region']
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
    print('\nMejor configuración (validación):')
    print(mejor.to_string())

    resultado_test = evaluar_test(mejor)
    pd.DataFrame([resultado_test]).to_csv(CSV_TEST, index=False)
    print(f'Guardado: {CSV_TEST}')
    print('\nResultado en test:')
    print(resultado_test)

if __name__ == '__main__':
    main(REANUDAR)