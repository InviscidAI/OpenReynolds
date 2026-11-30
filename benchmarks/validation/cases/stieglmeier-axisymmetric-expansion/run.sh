# Two expansions and three grids side by side, one process each; the finest grid is what gets graded.
set -e
G="0.6 1 1.6"; p=()
for a in 14 18; do for f in $G; do
  mkdir -p c$a-$f/out; cp *.py c$a-$f/; cp -r reference c$a-$f/
  (cd c$a-$f && CORES=1 python3 build.py $a $f $([ $a = 14 ] && echo -30,0,10,20,40,60,120,160,200 || echo 0,10,20,40,80,120,160,200)) & p+=($!)
done; done
for x in ${p[@]}; do wait $x; done
for a in 14 18; do
  cp c$a-1.6/out/* out/
  (cat c$a-0.6/out/grid$a.csv; tail -qn1 c$a-1/out/grid$a.csv c$a-1.6/out/grid$a.csv) > out/grid$a.csv
done
