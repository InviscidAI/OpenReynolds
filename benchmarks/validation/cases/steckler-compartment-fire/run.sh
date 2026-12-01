set -e
run() { mkdir -p $1; cp build.py $1/; sed -i 's#"\.\."#"../.."#' $1/build.py; (cd $1 && CORES=$4 python3 build.py $2 $3 > log.build 2>&1) & pids="$pids $!"; }
run a 0.085 0.7 1; run b 0.067 0.7 2; run c 0.054 0.7 4; run d 0.085 1.0 1
rc=0; for p in $pids; do wait $p || rc=1; done
tail -n 4 ?/log.build || true
[ $rc = 0 ] || { tail -n 25 ?/log.b*; exit 1; }
cp c/out/* out/; for q in door room; do cp d/out/$q.csv out/${q}_q1.csv; done
(echo "dx_m,convective_fraction,cells,out_kgs,in_kgs,zn_m,Tdoor_top_C,heat_out_kW"; cat ?/out/row.csv) > out/rows.csv
