# CTA → Tmax en espacio MNI (modelo `base`)

Genera el mapa Tmax a partir de la CTA de fase única, condicionado por un prompt de oclusión: el vaso ocluido según TA36 y su lado. Todo se hace en espacio MNI. El generador es una U-Net 2,5D (3 cortes) con FiLM para el prompt, un prior de atlas por territorio y un discriminador PatchGAN.

## Resultados (ISLES'24, CV de 5 folds, 144 casos, evaluado en el espacio del paciente)

| Modelo | Dice Tmax>6 | MAE en lesión | Error de volumen (calibrado) | r volumen |
|---|---|---|---|---|
| CTA (`base`) | 0,561 | 4,99 s | 52,9 (50,8) ml | 0,65 |

## Pipeline

1. `registra_mni.py --isles <ISLES24/train> --atles <atlas> --casos tots.txt --out mni`: registra cada caso a MNI y guarda la transformación.
2. `registra_extra.py` (CTA y máscara de vasos) y `registra_mapes.py` (CBF, CBV, MTT): aplican esa transformación al resto de imágenes.
3. `inicialitza_atles.py --mni_dir mni --vasos vas_ocluit_i_territori.json --train cv/fK_train.txt --out cv/taula_fK.npy`: crea la tabla inicial del prior de atlas (ya incluida en `cv/`).
4. `bash cv_lanza.sh base "--entrada cta"`: entrena los 5 folds en paralelo y deja los resultados en `exp_cv/base_fK`.
5. `python avalua_cv.py --configs base --out exp_cv/aval`: evalúa en el espacio del paciente, con bootstrap.

- `vas_ocluit_i_territori.json`: el prompt de oclusión de cada caso.
- `cv/`: los splits de la CV y las tablas del atlas.
- Las rutas a ISLES'24 están fijas en `dades.py` (`FENOTIP`) y en `avalua_cv.py` (`ISLES`); hay que cambiarlas a las vuestras.
