set -e
# Each grid starts from the one before it, so that all of them start from a burning jet.
prev=""
for f in 0.5 0.75 1.1; do
  mkdir -p g$f; cp build.py g$f/; sed -i 's#"\.\."#"../.."#' g$f/build.py
  [ $f = 1.1 ] && it=8000 || it=6000
  (cd g$f && CORES=$CORES python3 build.py $f $it $prev > log.build 2>&1) || { grep -c Execution g$f/log.reactingFoam; grep -E "min/max|bounding" g$f/log.reactingFoam | tail -n 40; tail -n 8 g$f/log.mapFields; exit 1; }
  prev=../g$f
done
mkdir -p out; cp g1.1/out/* out/
for f in 0.5 0.75; do for q in axial x12; do cp g$f/out/$q.csv out/${q}_g$f.csv; done; done
