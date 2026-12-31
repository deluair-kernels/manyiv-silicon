clear all
set more off
use input.dta
unab inst : z*
mata:
real scalar manyse(real matrix U, real colvector h, real colvector y, real colvector x, real scalar b, real scalar den)
{
    real colvector e, r, w
    real scalar v, s
    e = y - b*x
    r = x - e*(cross(e,x)/cross(e,e))
    w = e:*r
    v = sum(((U*cross(U,r)-h:*r):*e):^2)
    s = v + sum(cross(U,w,U):^2) - sum((h:*w):^2)
    return(sqrt(max((s,0.1*v)))/abs(den))
}
real rowvector manycore(real matrix Z, real colvector y, real colvector x)
{
    real matrix U, Q, B, G, S
    real colvector h, px, py, j, m
    real rowvector q, phi, den, beta
    real scalar k, n, a, b, xx, xy, yy, l, r, t
    k = cols(Z)
    n = rows(Z)
    U = Z*luinv(cholesky(cross(Z,Z)))'
    h = rowsum(U:^2)
    px = U*cross(U,x)
    py = U*cross(U,y)
    m = 1:-h
    j = (px-h:*x):/m
    Q = cross((y,x),(py,px)-h:*(y,x))
    xx = cross(x,x)
    xy = cross(x,y)
    yy = cross(y,y)
    l = yy*xx-xy^2
    r = yy*Q[2,2]+xx*Q[1,1]-2*xy*Q[1,2]
    t = det(Q)
    a = (r-sqrt(r*r-4*l*t))/(2*l)
    b = (a-(1-a)/n)/(1-(1-a)/n)
    den = Q[2,2]:-(a,b)*xx
    beta = (Q[1,2]:-(a,b)*xy):/den
    B = (y:*(y-py),-y:*(x-px)-x:*(y-py),x:*(x-px)):/m
    G = (vec(cross(U,B[,1],U)),vec(cross(U,B[,2],U)),vec(cross(U,B[,3],U)))
    S = (cross(G,G)-cross(h:*B,h:*B))*2/k
    phi = (S[1,1],2*S[1,2],S[2,2]+2*S[1,3],2*S[2,3],S[3,3])
    q = (Q[1,1],Q[1,2],Q[2,2])
    return((xy/xx,cross(px,y)/cross(px,x),cross(j,y)/cross(j,x),q[2]/q[3],beta,a,b,q[3]/sqrt(k*phi[5]),phi[5],q,q:*(1,-2,1)/sqrt(k),phi,max(h),manyse(U,h,y,x,beta[1],den[1]),manyse(U,h,y,x,beta[2],den[2])))
}
Z = st_data(., tokens(st_local("inst")))
y = st_data(., "y")
x = st_data(., "x")
end
timer clear
timer on 1
mata: result = manycore(Z,y,x)
timer off 1
quietly timer list 1
scalar ms = r(t1)*1000
mata: st_matrix("result",result)
file open out using mata.txt, write replace
file write out %21.16g (ms)
forvalues i=1/24 {
    file write out " " %24.17g (result[1,`i'])
}
file write out _n
file close out
