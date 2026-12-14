cd "$(dirname "$0")"
NOM=$1; EXTRA=$2
BASE="--mni_dir mni --vasos vas_ocluit_i_territori.json --aug_fort --dropout 0.2 --wd 1e-4 --pes_lesio 3 --lambda_dice 0.5 --criteri dice --epoques 30 --workers 2"
mkdir -p exp_cv
for k in 0 1 2 3 4; do
  python -u entrena.py $BASE --train cv/f${k}_train.txt --val cv/f${k}_val.txt --taula cv/taula_f$k.npy $EXTRA --out exp_cv/${NOM}_f$k > exp_cv/${NOM}_f$k.log 2>&1 &
done
wait
