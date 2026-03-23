using LinearAlgebra
using SparseArrays

function conjugate_gradient(A, b; x0 = nothing, tol = 1e-10, max_iter = 1000)
    n = length(b)

    # Provjera da li je matrica SPD
    if !(issymmetric(A) && isposdef(Matrix(A)))
        @warn "Matrica nije simetrična pozitivno definitna (SPD). Konvergencija nije garantovana."
    end

    x = isnothing(x0) ? zeros(n) : x0

    r = b - A * x
    p = copy(r)
    rsold = dot(r, r)

    for i in 1:max_iter
        Ap = A * p
        alpha = rsold / dot(p, Ap)

        x = x + alpha * p
        r = r - alpha * Ap

        rsnew = dot(r, r)

        if sqrt(rsnew) < tol
            println("Konvergencija postignuta u $i iteracija.")
            return x
        end

        p = r + (rsnew / rsold) * p
        rsold = rsnew
    end

    @warn "Algoritam nije konvergirao u maksimalnom broju iteracija."
    return x
end


println("------ TEST 1 (2x2 matrica) ------")
A1 = [4.0 1.0; 1.0 3.0]
b1 = [1.0, 2.0]
println(conjugate_gradient(A1,b1))

println("\n------ TEST 2 (3x3 SPD matrica) ------")
A2 = [4.0 1.0 0.0;
      1.0 3.0 1.0;
      0.0 1.0 2.0]
b2 = [1.0,2.0,3.0]
println(conjugate_gradient(A2,b2))

println("\n------ TEST 3 (Sa pocetnim pogadjanjem x0) ------")
x0 = [1.0,1.0]
println(conjugate_gradient(A1,b1,x0=x0))

println("\n------ TEST 4 (Sparse matrica 5x5) ------")
A4 = spdiagm(-1 => fill(-1.0,4), 0 => fill(4.0,5), 1 => fill(-1.0,4))
b4 = ones(5)
println(conjugate_gradient(A4,b4))

println("\n------ TEST 5  (provjera @warn ako nije simetricna ) ------")

A5 = [0.0 1.0;
      1.0 0.0]   # nije pozitivno definitna

b5 = [1.0, 2.0]

println(conjugate_gradient(A5, b5, max_iter=2))

println("\n------ TEST 6 (Ekstra velika sparse matrica 1000x1000) ------")

n = 1000
A6 = spdiagm(-1 => fill(-1.0,n-1), 0 => fill(4.0,n), 1 => fill(-1.0,n-1))  # tridiagonalna 
b6 = ones(n)

sol6 = conjugate_gradient(A6,b6,tol=1e-8,max_iter=5000)

println("Cijelo rjesenje x:")
println(sol6)



