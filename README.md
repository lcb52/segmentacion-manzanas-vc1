# segmentacion-manzanas-vc1

## Puesta en marcha

Las carpetas `dataset_preprocesado_grid/` y `dataset_preprocesado_test/` **no se
incluyen en el repo** porque ocupan mucho espacio. Se generan localmente:

1. Instalar las dependencias (numpy, pandas, opencv-python, matplotlib, optuna y tqdm).
2. Abrir el repo desde esta carpeta y ejecutar **`preprocesado.ipynb`** completo.
   Crea 66 configuraciones en `dataset_preprocesado_grid/` y 30 imágenes en
   `dataset_preprocesado_test/`, con los mismos ids que ya usan los CSV de
   `resultados/` (verificado).
3. Con esas dos carpetas ya funcionan los scripts `modelo_*.py` y el notebook
   `test_por_imagen.ipynb`, que lee la mejor configuración de
   `resultados/<modelo>/resumen.csv`.

Los datos originales (`dataset_manzanas/` y `manzanas_test_set/`) y los resultados
ya están incluidos, así que no hace falta reentrenar para evaluar en test.
