# Small finite element helpers for the verification tests: linear elasticity
# (plane strain in 2D), a Newton solver with contact, and explicit central differences.

using Ferrite, SparseArrays, LinearAlgebra, SurfaceContact

"Merge two grids of the same cell type into one. Facet sets get the prefixes `lower_` and `upper_`."
function merge_grids(g1::Grid, g2::Grid)
    n1, c1 = getnnodes(g1), getncells(g1)
    shift(c::C) where {C} = C(map(n -> n + n1, c.nodes))
    cells = vcat(g1.cells, [shift(c) for c in g2.cells])
    nodes = vcat(g1.nodes, g2.nodes)
    fs = Dict{String, Set{FacetIndex}}()
    for (k, v) in g1.facetsets
        fs["lower_" * k] = Set(v)
    end
    for (k, v) in g2.facetsets
        fs["upper_" * k] = Set(FacetIndex(f.idx[1] + c1, f.idx[2]) for f in v)
    end
    return Grid(cells, nodes; facetsets = fs)
end

function make_dh(grid)
    dim = Ferrite.getspatialdim(grid)
    ip = Ferrite.geometric_interpolation(getcelltype(grid))
    dh = DofHandler(grid)
    add!(dh, :u, ip^dim)
    close!(dh)
    return dh
end

function _cellvalues(grid)
    dim = Ferrite.getspatialdim(grid)
    ip = Ferrite.geometric_interpolation(getcelltype(grid))
    return CellValues(QuadratureRule{Ferrite.getrefshape(ip)}(2), ip^dim, ip)
end

"Linear elastic stiffness matrix (plane strain in 2D)."
function elastic_stiffness(dh, E, ν)
    grid = dh.grid
    dim = Ferrite.getspatialdim(grid)
    G = E / (2(1 + ν)); λ = E * ν / ((1 + ν) * (1 - 2ν))
    δ(i, j) = i == j ? 1.0 : 0.0
    C = SymmetricTensor{4, dim}((i, j, k, l) -> λ * δ(i, j) * δ(k, l) + G * (δ(i, k) * δ(j, l) + δ(i, l) * δ(j, k)))
    cv = _cellvalues(grid)
    K = allocate_matrix(dh)
    asm = start_assemble(K)
    n = getnbasefunctions(cv)
    ke = zeros(n, n)
    for cell in CellIterator(dh)
        reinit!(cv, cell)
        fill!(ke, 0)
        for q in 1:getnquadpoints(cv)
            dΩ = getdetJdV(cv, q)
            for i in 1:n
                εi = shape_symmetric_gradient(cv, q, i)
                for j in 1:n
                    ke[i, j] += (εi ⊡ C ⊡ shape_symmetric_gradient(cv, q, j)) * dΩ
                end
            end
        end
        assemble!(asm, celldofs(cell), ke)
    end
    return K
end

"Lumped (row-sum) mass vector."
function lumped_mass(dh, ρ)
    cv = _cellvalues(dh.grid)
    m = zeros(ndofs(dh))
    n = getnbasefunctions(cv)
    for cell in CellIterator(dh)
        reinit!(cv, cell)
        cd = celldofs(cell)
        for q in 1:getnquadpoints(cv)
            dΩ = getdetJdV(cv, q)
            for i in 1:n, j in 1:n
                m[cd[i]] += ρ * (shape_value(cv, q, i) ⋅ shape_value(cv, q, j)) * dΩ
            end
        end
    end
    return m
end

"""
Newton solution of K u + f_contact(u) = fext with the constraints in `ch`, with a
backtracking line search on the residual norm (changes of stick/slip or open/closed
status make the residual non-smooth, and full Newton steps can cycle). Commits the
contact state on convergence. Returns the residual norm history.
"""
function newton!(u, K, fext, ch, pairs; tol = 1.0e-8, maxit = 30)
    apply!(u, ch)
    hist = Float64[]
    residual(v) = (r = K * v - fext; contact_residual!(r, pairs, v); apply_zero!(r, ch); norm(r))
    for _ in 1:maxit
        r = K * u - fext
        Kc = contact_residual_and_tangent!(r, pairs, u)
        A = K + Kc
        apply_zero!(A, r, ch)
        push!(hist, norm(r))
        if hist[end] < tol
            update_contact!(pairs)
            return hist
        end
        Δ = A \ r
        α = 1.0
        while α > 1 / 64 && residual(u - α * Δ) > hist[end]
            α /= 2
        end
        u .-= α .* Δ
    end
    error("Newton did not converge: residuals $(hist)")
end

"Nodes on a facet set."
facet_nodes(grid, name) = ContactSurface(grid, name).nodes

"Finite-difference check of the contact tangent at `u`."
function tangent_error(pairs, u; h = 1.0e-7)
    r = zeros(length(u))
    Kc = Matrix(contact_residual_and_tangent!(r, pairs, u))
    Kfd = zeros(length(u), length(u))
    for j in eachindex(u)
        up = copy(u); up[j] += h
        um = copy(u); um[j] -= h
        Kfd[:, j] = (contact_residual!(zeros(length(u)), pairs, up) - contact_residual!(zeros(length(u)), pairs, um)) / 2h
    end
    return norm(Kc - Kfd) / norm(Kfd)
end
