set -e
# tag fluid dx(m) end(s) 2D|3D ranks, side by side. Oil is solved in 3D (half the 62 mm width, no-slip side wall)
# as well as in 2D; water in 2D only.
go() { mkdir -p ../g$1 && cp build.py vof.py motion_*.csv ../g$1/ && (cd ../g$1 && mkdir -p out && python3 build.py $2 $3 $4 $5 $6 > log.build 2>&1 || { tail -60 log.build; touch failed; }) & }
go o1 oil 0.006 7.8 2D 1
go o2 oil 0.004 7.8 2D 1
go p1 oil 0.009 5.0 3D 1
go p2 oil 0.006 5.0 3D 1
go w1 water 0.006 7.8 2D 1
go w2 water 0.004 7.8 2D 1
go w3 water 0.003 7.8 2D 1
wait
python3 collect.py o1 o2 p1 p2 w1 w2 w3
