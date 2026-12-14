# CTA → Tmax en espacio MNI (modelo `base`)

Genera el mapa Tmax a partir de la CTA de fase única, condicionado por un prompt de oclusión: el vaso ocluido según TA36 y su lado. Todo se hace en espacio MNI. El generador es una U-Net 2,5D (3 cortes) con FiLM para el prompt, un prior de atlas por territorio y un discriminador PatchGAN.

## Resultados (ISLES'24, CV de 5 folds, 144 casos, evaluado en el espacio del paciente)

| Modelo | Dice Tmax>6 | MAE en lesión | Error de volumen (calibrado) | r volumen |
|---|---|---|---|---|
| CTA (`base`) | 0,561 | 4,99 s | 52,9 (50,8) ml | 0,65 |

## Pipeline

1. `registra_mni.py --isles <ISLES24/train> --atles atlas_territories.nii.gz --casos tots.txt --out mni`: registra la NCCT y el Tmax de cada caso a MNI y guarda la transformación.
2. `registra_extra.py --isles <ISLES24/train> --vasos_dir <seg_TA36> --casos tots.txt --mni_dir mni`: lleva la CTA y la máscara de vasos a MNI. `registra_mapes.py` hace lo mismo con CBF, CBV y MTT, que son opcionales.
3. `inicialitza_atles.py --mni_dir mni --vasos vas_ocluit_i_territori.json --train cv/fK_train.txt --out cv/taula_fK.npy`: crea la tabla inicial del prior de atlas (ya incluida en `cv/`).
4. `bash cv_lanza.sh base "--entrada cta"`: entrena los 5 folds en paralelo y deja los resultados en `exp_cv/base_fK`.
5. `python avalua_cv.py --configs base --out exp_cv/aval`: evalúa en el espacio del paciente, con bootstrap.

- `vas_ocluit_i_territori.json`: el prompt de oclusión de cada caso.
- `cv/`: los splits de la CV y las tablas del atlas.
- Las rutas a ISLES'24 están fijas en `dades.py` (`FENOTIP`) y en `avalua_cv.py` (`ISLES`); hay que cambiarlas a las vuestras.

## Requisitos

`pip install -r requirements.txt`. Probado con Python 3.14, torch 2.12 y CUDA 13: unos 4,5 min por época en cada fold, con los 5 folds en paralelo en una sola GPU.

## Datos que no están en el repo

- **ISLES'24** (train): NCCT, CTA, Tmax y fenotipo (`*_demographic_baseline.xlsx`, de donde sale el NIHSS).
- **Atlas de territorios** `atlas_territories.nii.gz` (atlas de territorios vasculares en MNI, 10 regiones). Se pasa con `--atles` en el paso 1, que lo guarda como `mni/atles_mni.nii.gz`.
- **Segmentaciones de vasos TA36** (una `.nii.gz` por caso): las pide el paso 2 (`--vasos_dir`). El prompt de oclusión que sale de ellas ya está calculado en `vas_ocluit_i_territori.json`.
- **Pesos entrenados**: no se suben (`*.pt` está en `.gitignore`).
