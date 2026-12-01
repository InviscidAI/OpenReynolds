set -e
for n in 6 10 16; do
  for H in 0 1 2 3 4 5 6 7 8 9 10 11 12; do
    [ $n != 16 ] && [ $H != 0 ] && [ $H != 4 ] && [ $H != 8 ] && [ $H != 12 ] && continue
    mkdir -p g${n}_$H; cp build.py g${n}_$H/; sed -i 's#"\.\."#"../.."#' g${n}_$H/build.py
    echo "cd g${n}_$H && python3 build.py $n $H > log.build 2>&1"
  done
done > jobs
xargs -P $CORES -d '\n' -I{} bash -c '{}' < jobs || { tail -n 20 g*/log.build; exit 1; }
(echo "cells_per_radius,cells,H_kG,Ha,drop_ratio,last_change"; cat g*/out/row.csv | sort -t, -k1,1n -k3,3n) > out/ratio.csv
python3 - <<'P'
import sys; sys.path.insert(0, "..")
import foamkit as fk, json
m = json.load(open("g16_12/out/meta.json")); fk.meta(**m)
P
