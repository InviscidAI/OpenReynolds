set -e
# three grids side by side, each serial
for dx in 0.006 0.004 0.003; do
  mkdir -p ../g$dx && cp build.py vof.py ../g$dx/
  (cd ../g$dx && mkdir -p out && python3 build.py $dx > log.build 2>&1 || { tail -50 log.build; touch failed; }) &
done
wait
python3 collect.py 0.006 0.004 0.003
