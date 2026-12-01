set -e
for n in 8 12 18; do for c in 1 2 3 4; do
  mkdir -p g${n}_$c; cp build.py g${n}_$c/; cp -r reference g${n}_$c/; sed -i 's#"\.\."#"../.."#' g${n}_$c/build.py
  echo "cd g${n}_$c && python3 build.py $n $c > log.build 2>&1"
done; done > jobs
tac jobs | xargs -P $CORES -d '\n' -I{} bash -c '{}' || { tail -n 20 g*/log.build; exit 1; }
(echo "grid,cells,case,u_ms,Re,drag_N,weight_N,iters"; cat g*/out/row.csv | sort -t, -k1,1n -k3,3n) > out/u.csv
cp g18_4/out/meta.json out/
cp g18_4/out/wake.csv out/
