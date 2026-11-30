set -e
go() { mkdir -p ../g$1 && cp build.py vof.py *.csv ../g$1/ && (cd ../g$1 && mkdir -p out && python3 build.py $2 $3 > log.build 2>&1 || { tail -60 log.build; touch failed; }) & }
go m1 0.6 2
go m2 0.78 6
wait
python3 collect.py m1 m2
