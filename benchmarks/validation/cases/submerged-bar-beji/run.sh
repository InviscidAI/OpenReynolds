set -e
go() { mkdir -p ../g$1 && cp build.py vof.py ../g$1/ && (cd ../g$1 && mkdir -p out && python3 build.py $2 $3 > log.build 2>&1 || { tail -60 log.build; touch failed; }) & }
go s0 0.5 32
go s1 0.71 32
go s2 1.0 32
wait
python3 collect.py s0 s1 s2
