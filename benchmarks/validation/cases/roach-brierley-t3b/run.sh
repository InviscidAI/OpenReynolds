# The grids run side by side, one process each; the finest is what gets graded.
set -e
G="0.6 1 1.6"; p=()
for f in $G; do
  mkdir -p g$f/out; cp *.py g$f/; cp -r reference g$f/
  (cd g$f && CORES=1 python3 build.py $f) & p+=($!)
done
for x in ${p[@]}; do wait $x; done
cp g1.6/out/* out/
(cat g0.6/out/grid.csv; tail -qn1 g1/out/grid.csv g1.6/out/grid.csv) > out/grid.csv
