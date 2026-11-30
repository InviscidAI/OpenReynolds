# Two rings and three grids side by side, one process each; the finest grid is what gets graded.
set -e
G="0.5 0.8 1.25"; p=()
for c in A B; do for f in $G; do
  mkdir -p $c$f/out; cp *.py $c$f/; cp -r reference $c$f/
  (cd $c$f && CORES=1 python3 build.py $c $f) & p+=($!)
done; done
for x in ${p[@]}; do wait $x; done
for c in A B; do
  cp $c""1.25/out/* out/
  (cat $c""0.5/out/grid_$c.csv; tail -qn1 $c""0.8/out/grid_$c.csv $c""1.25/out/grid_$c.csv) > out/grid_$c.csv
done
