set -e
for f in 0.6 1.0 1.6; do
  mkdir -p g$f; cp build.py g$f/; sed -i 's#"\.\."#"../.."#' g$f/build.py
  (cd g$f && python3 build.py $f > log.build 2>&1) & pids="$pids $!"
done
for p in $pids; do wait $p; done
cat g*/log.build
cp g1.6/out/* out/
(head -1 g0.6/out/grid.csv; for f in 0.6 1.0 1.6; do tail -1 g$f/out/grid.csv; done) > out/grid.csv
