# Five wall angles and three grids side by side, one process each; the finest grid is what gets graded.
set -e
G="0.5 0.8 1.25"; p=()
for a in 10 15 20 25 45; do for f in $G; do
  mkdir -p c$a-$f/out; cp *.py c$a-$f/; cp -r reference c$a-$f/
  (cd c$a-$f && CORES=1 python3 build.py $a $f) & p+=($!)
done; done
for x in ${p[@]}; do wait $x; done
for a in 10 15 20 25 45; do
  cp c$a-1.25/out/* out/
  (cat c$a-0.5/out/grid$a.csv; tail -qn1 c$a-0.8/out/grid$a.csv c$a-1.25/out/grid$a.csv) > out/grid$a.csv
done
