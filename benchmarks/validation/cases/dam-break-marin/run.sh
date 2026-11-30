set -e
go() { mkdir -p ../g$1 && cp build.py vof.py ../g$1/ && (cd ../g$1 && mkdir -p out && python3 build.py $2 $3 6.0 > log.build 2>&1 || { tail -60 log.build; touch failed; }) & }
go m1 0.030 1
go m2 0.022 2
go m3 0.016 5
wait
python3 collect.py m1 m2 m3
