clear all
set more off
use input.dta
timer clear
timer on 1
quietly ivregress 2sls y (x = z*), noconstant
timer off 1
scalar beta = _b[x]
quietly timer list 1
scalar ms = r(t1)*1000
file open out using stata.txt, write replace
file write out %21.16g (ms) " " %24.17g (beta) _n
file close out
