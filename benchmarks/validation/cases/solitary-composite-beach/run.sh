set -e
go() { mkdir -p ../g$1 && cp build.py vof.py ../g$1/ && (cd ../g$1 && mkdir -p out && python3 build.py $2 $3 > log.build 2>&1 || { tail -60 log.build; touch failed; }) & }
go a1 A 0.7
go a2 A 1.0
go a3 A 1.4
go b1 B 0.5
go b2 B 0.7
go b3 B 1.0
wait
python3 collect.py a1 a2 a3 b1 b2 b3
