# Independent base R implementation of the same 24 statistics.
invisible(compiler::enableJIT(0))
f <- file("input.bin", "rb")
seek(f, 64)
dims <- as.integer(commandArgs(trailingOnly = TRUE))
n <- dims[1]
k <- dims[2]
np <- 8 * ceiling(n/8)
m <- matrix(readBin(f, "double", np*(k+2)), np)[seq_len(n), ]
close(f)
y <- m[,1]
x <- m[,2]
Z <- m[,-(1:2)]
core <- function() {
    U <- Z %*% chol2inv_tri
    h <- rowSums(U^2)
    proj <- function(v) drop(U %*% crossprod(U,v))
    px <- proj(x)
    py <- proj(y)
    j <- (px-h*x)/(1-h)
    xx <- sum(x*x)
    xy <- sum(x*y)
    V <- cbind(y,x)
    Q <- crossprod(V,cbind(py,px)-h*V)
    a <- min(eigen(solve(crossprod(V),Q),only.values=TRUE)$values)
    b <- (a-(1-a)/n)/(1-(1-a)/n)
    den <- Q[2,2]-c(a,b)*xx
    beta <- (Q[1,2]-c(a,b)*xy)/den
    gram <- function(w) crossprod(U,w*U)
    se <- function(i) {
        e <- y-beta[i]*x
        r <- x-e*sum(e*x)/sum(e*e)
        v <- sum(((proj(r)-h*r)*e)^2)
        w <- e*r
        sqrt(max(v+sum(gram(w)^2)-sum((h*w)^2),0.1*v))/abs(den[i])
    }
    W <- cbind(y*(y-py),-y*(x-px)-x*(y-py),x*(x-px))/(1-h)
    S <- (crossprod(apply(W,2,function(w) c(gram(w))))-crossprod(h*W))*2/k
    phi <- c(S[1,1],2*S[1,2],S[2,2]+2*S[1,3],2*S[2,3],S[3,3])
    q <- Q[c(1,3,4)]
    c(xy/xx,sum(px*y)/sum(px*x),sum(j*y)/sum(j*x),q[2]/q[3],
      beta,a,b,q[3]/sqrt(k*phi[5]),phi[5],q,q*c(1,-2,1)/sqrt(k),phi,
      max(h),se(1),se(2))
}
start <- proc.time()[3]
chol2inv_tri <- backsolve(chol(crossprod(Z)),diag(k))
result <- core()
elapsed <- (proc.time()[3]-start)*1000
writeLines(sprintf("%.17g",c(elapsed,result)),"r.txt")
