set -e
go() { mkdir -p ../g$1 && cp build.py vof.py ../g$1/ && (cd ../g$1 && mkdir -p out && python3 build.py $2 $3 $4 > log.build 2>&1 || { tail -60 log.build; touch failed; }) & }
go a1 A 0.75 1
go a2 A 1.1 3
go c0 C 0.55 1
go c1 C 0.75 1
wait
python3 collect.py a1 a2 c0 c1
