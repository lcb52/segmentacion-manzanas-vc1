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
NOMBRE_MODELO = 'watershed'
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
LIMITES_FG = (0.20, 0.75)           # p mínima para el primer plano
LIMITES_REGION = (0.20, 0.75)       # p media mínima para aceptar una región
APERTURAS = (3, 5, 7)               # apertura antes de la transformada de distancia
TAM_MARCAS = (3, 5, 7, 9)           # tamaño del kernel de máximos locales


# Modelo de Color
def _gaussiana(x, prior):
    """Parámetros de una gaussiana: media, covarianza inversa, logdet, prior."""
    cov = np.cov(x.T).reshape(x.shape[1], x.shape[1])
    cov = cov + REGULARIZACION * np.eye(x.shape[1])
    return (x.mean(axis=0), np.linalg.inv(cov),
            np.linalg.slogdet(cov)[1], np.log(prior))


def _log_verosimilitud(x, mu, inv, logdet, log_prior):
    d = x - mu
    maha = np.einsum('ij,jk,ik->i', d, inv, d)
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
    llr = (_log_verosimilitud(x, *modelo['manzana'])
           - _log_verosimilitud(x, *modelo['fondo']))
    p = (1.0 / (1.0 + np.exp(-np.clip(llr, -30, 30)))).astype(np.float32)
    p = p.reshape(alto, ancho)
    return cv.GaussianBlur(p, (0, 0), sigma) if sigma > 0 else p



# Wstershed con Transformada de Distancia
def gradiente(pila):
    """Imagen Lab de 3 canales suavizada, entrada de 'cv.watershed'."""
    lab = np.ascontiguousarray(pila[..., [0, 1, 2]])
    return cv.GaussianBlur(lab, (3, 3), 0)


def _marcadores(fg, apertura, tam_marca):
    """Marcadores de watershed a partir de la transformada de distancia.

    'fg' es la máscara de primer plano (0/255). Se abre para eliminar
    píxeles sueltos, se calcula la distancia de cada píxel al fondo y se
    toman los máximos locales como centros de las manzanas. El fondo seguro
    queda marcado con 1 y cada máximo con una etiqueta > 1, como exige
    'cv.watershed'.
    """
    nucleo = cv.getStructuringElement(cv.MORPH_ELLIPSE, (apertura, apertura))
    fg = cv.morphologyEx(fg, cv.MORPH_OPEN, nucleo)
    if not np.any(fg):
        return np.ones_like(fg, dtype=np.int32), fg

    dist = cv.distanceTransform(fg, cv.DIST_L2, 5)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (tam_marca, tam_marca))
    maximos = ((dist >= cv.dilate(dist, kernel)) & (dist > 0)).astype(np.uint8)

    n, etiquetas = cv.connectedComponents(maximos, connectivity=8)
    marcadores = np.zeros(fg.shape, dtype=np.int32)
    if n > 1:
        marcadores[etiquetas > 0] = etiquetas[etiquetas > 0] + 1
    elif dist.max() > 0:
        # Si el kernel es tan grande que elimina el máximo local, se usa el
        # píxel más alejado del fondo como única semilla.
        y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
        marcadores[y, x] = 2

    # Solo se marca como fondo seguro el exterior del primer plano dilatado.
    # La banda intermedia queda sin etiqueta para que watershed encuentre el
    # borde; si se marcara todo el fondo, el marcador de fondo invadiría el
    # objeto.
    seguro_bg = cv.bitwise_not(cv.dilate(fg, nucleo))
    marcadores[seguro_bg == 255] = 1
    return marcadores, fg


def segmentar(p, grad, umbral_fg, umbral_region, apertura, tam_marca, escala):
    """Umbraliza p, separa con Watershed y clasifica las regiones resultantes."""
    fg = np.where(p >= umbral_fg, 255, 0).astype(np.uint8)
    marcadores, fg = _marcadores(fg, int(apertura), int(tam_marca))
    if int(marcadores.max()) <= 1:
        return np.zeros_like(fg)

    marcadores = cv.watershed(grad, marcadores)
    etiquetas = np.where(marcadores > 1, marcadores, 0).astype(np.int32)
    n = int(etiquetas.max()) + 1
    if n <= 1:
        return np.zeros_like(fg)

    plano = etiquetas.ravel()
    suma = np.bincount(plano, weights=p.ravel(), minlength=n)
    cuenta = np.bincount(plano, minlength=n)
    media = suma / np.maximum(cuenta, 1)

    validas = media >= umbral_region
    validas[0] = False
    m = np.where(validas[etiquetas], 255, 0).astype(np.uint8)
    return limpiar(m, escala)


# # Búsqueda sobre una configuración de preprocesado
def parametros_trial(trial):
    """Espacio de búsqueda de Optuna para una configuración de preprocesado."""
    grupo = trial.suggest_categorical('espacio', list(GRUPOS))
    sigma = trial.suggest_categorical('sigma', SIGMAS_SUAVIZADO)
    umbral_fg = trial.suggest_float('umbral_fg', *LIMITES_FG)
    umbral_region = trial.suggest_float('umbral_region', *LIMITES_REGION)
    apertura = trial.suggest_categorical('apertura', list(APERTURAS))
    tam_marca = trial.suggest_categorical('tam_marca', list(TAM_MARCAS))
    return grupo, sigma, umbral_fg, umbral_region, apertura, tam_marca


def _limitar(muestra, etiqueta, max_muestras=MAX_MUESTRAS, semilla=SEMILLA):
    """Submuestrea si se supera 'max_muestras' (igual que 'cargar_datos')."""
    if len(muestra) > max_muestras:
        rng = np.random.default_rng(semilla)
        sel = rng.choice(len(muestra), max_muestras, replace=False)
        muestra, etiqueta = muestra[sel], etiqueta[sel]
    return muestra, etiqueta


def cargar_dev(nombres, indices, ruta):
    """Carga cada imagen de dev una vez: pila, máscara, gradiente y muestra."""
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
            'grad': gradiente(pila),
            'muestra': pix[::PASO_MUESTREO],
            'etiqueta': ref.ravel()[::PASO_MUESTREO] == 255,
        }
    return datos


def modelo_fold(fold, grupo, muestras, modelos):
    """Gaussiana por clase ajustada con el train de un fold."""
    clave = (fold, grupo)
    if clave not in modelos:
        muestra, etiqueta = muestras[fold]
        modelos[clave] = ajustar(seleccionar(muestra, grupo), etiqueta)
    return modelos[clave]


def mapas_de(fold, grupo, sigma, validacion, muestras, modelos, cache_mapas):
    """Mapas p(manzana) reutilizados entre trials con el mismo sigma."""
    clave = (fold, grupo, sigma)
    if clave not in cache_mapas:
        modelo = modelo_fold(fold, grupo, muestras, modelos)
        cache_mapas[clave] = [
            probabilidad(seleccionar(pila, grupo).astype(np.float32),
                         modelo, sigma)
            for pila, _ in validacion[fold]]
    return cache_mapas[clave]


def objetivo(trial, k, validacion, gradientes, escala, muestras, modelos,
             cache_mapas, base, filas):
    """Puntúa una configuración de Optuna con k-fold sobre dev."""
    (grupo, sigma, umbral_fg, umbral_region,
     apertura, tam_marca) = parametros_trial(trial)
    medias_fold = []
    for fold in range(k):
        mapas = mapas_de(fold, grupo, sigma * escala, validacion, muestras,
                         modelos, cache_mapas)
        pares = [((p, g), ref)
                 for p, g, (_, ref) in zip(mapas, gradientes[fold],
                                           validacion[fold])]
        medias_fold.append(medias_metricas(evaluar(
            pares, lambda par: segmentar(
                par[0], par[1], umbral_fg, umbral_region,
                int(apertura), int(tam_marca), escala))))

    resumen = resumen_metricas(medias_fold)
    filas.append({**base, 'espacio': grupo, 'sigma': sigma,
                  'umbral_fg': umbral_fg,
                  'umbral_region': umbral_region,
                  'apertura': int(apertura),
                  'tam_marca': int(tam_marca), **resumen})
    return resumen[METRICA]


def probar_config(ruta, n_trials=N_TRIALS, k=K_FOLDS):
    """Optimiza Watershed con k-fold sobre dev; devuelve un DataFrame."""
    cfg = datos_config(ruta)
    escala = cfg['escala']
    nombres, dev = leer_dev_completo(ruta)
    folds = folds_kfold(dev, k, FRAC_AJUSTE)
    datos = cargar_dev(nombres, dev, ruta)

    conjuntos_val = [set(int(i) for i in f) for f in folds]
    validacion = [[datos[int(i)]['val'] for i in f] for f in folds]
    gradientes = [[datos[int(i)]['grad'] for i in f] for f in folds]
    muestras = []
    for excluidos in conjuntos_val:
        train = [datos[int(i)] for i in dev if int(i) not in excluidos]
        muestras.append(_limitar(
            np.concatenate([d['muestra'] for d in train]),
            np.concatenate([d['etiqueta'] for d in train])))

    base = {**info_config(cfg),
            'n_ajuste': len(dev) - int(round(np.mean([len(f) for f in folds]))),
            'n_validacion': int(round(np.mean([len(f) for f in folds])))}

    modelos = {}
    cache_mapas = {}
    filas = []

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    muestreo_inicial = 2 * len(GRUPOS) * len(SIGMAS_SUAVIZADO)
    estudio = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(
            seed=SEMILLA, n_startup_trials=muestreo_inicial))
    estudio.optimize(
        partial(objetivo, k=k, validacion=validacion, gradientes=gradientes,
                escala=escala, muestras=muestras, modelos=modelos,
                cache_mapas=cache_mapas, base=base, filas=filas),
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

    modelo = ajustar(seleccionar(muestra, fila['espacio']), es_manzana)
    sigma = fila['sigma'] * escala
    pares = []
    for pila, ref in datos_test:
        p = probabilidad(
            seleccionar(pila, fila['espacio']).astype(np.float32),
            modelo, sigma)
        pares.append(((p, gradiente(pila)), ref))

    met = evaluar(pares, lambda par: segmentar(
        par[0], par[1], fila['umbral_fg'], fila['umbral_region'],
        int(fila['apertura']), int(fila['tam_marca']), escala))

    return {
        **info_config(cfg),
        'n_dev': len(dev),
        'n_test': len(test),
        'espacio': fila['espacio'],
        'sigma': fila['sigma'],
        'umbral_fg': fila['umbral_fg'],
        'umbral_region': fila['umbral_region'],
        'apertura': int(fila['apertura']),
        'tam_marca': int(fila['tam_marca']),
        **medias_metricas(met),
    }


# Ejecución
def _comprobar_csv_antiguo():
    """Evita reutilizar un 'pruebas.csv' del watershed anterior."""
    if not os.path.exists(CSV_PRUEBAS):
        return
    columnas = pd.read_csv(CSV_PRUEBAS, nrows=0).columns
    if 'umbral_fg' not in columnas:
        raise RuntimeError(
            'El CSV de watershed pertenece al modelo antiguo. '
            'Borra resultados/watershed/ (pruebas.csv, resumen.csv y '
            'test.csv) antes de ejecutar el watershed nuevo.')


def main(reanudar=REANUDAR, n_trials=N_TRIALS):
    cv.setNumThreads(N_HILOS_CV)
    os.makedirs(RUTA_SALIDA, exist_ok=True)
    _comprobar_csv_antiguo()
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
