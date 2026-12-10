# Assembly of contact forces and tangents into global vectors and matrices.
#
# Sign convention: contact is assembled as an internal force. With the residual
# r(u) = f_int(u) - f_ext, `contact_residual!(r, pair, u)` adds the contact part of
# f_int (minus the contact forces acting on the nodes), and the tangent is ∂r/∂u.

struct Triplets
    I::Vector{Int}
    J::Vector{Int}
    V::Vector{Float64}
end
Triplets() = Triplets(Int[], Int[], Float64[])

function _record!(s::ContactState, i, status, facet, g, n, fn, ft)
    s.status[i] = status; s.facet[i] = facet; s.gap[i] = g
    s.normal[i] = n; s.normal_force[i] = fn; s.friction_force[i] = ft
    return
end

function _open!(s::ContactState{dim}, i, g) where {dim}
    _record!(s, i, OPEN, 0, g, zero(Vec{dim, Float64}), 0.0, zero(Vec{dim, Float64}))
    return
end

# Deformable master ---------------------------------------------------------------------

function _evaluate!(r, c::ContactPair{dim, ContactSurface{N}}, u::AbstractVector, trip::Union{Nothing, Triplets}) where {dim, N}
    (c.evaluations % c.search_every == 0) && update_candidates!(c, u)
    c.evaluations += 1
    m = c.master
    s = c.state
    M = dim * (1 + 2N)
    for (i, node) in enumerate(c.slaves)
        xs = _position(c, u, node)
        best = 0; bestdist = Inf; bestg = Inf; bestξ = zero(Vec{dim - 1, Float64})
        for f in c.candidates[i]
            p = project(xs, _facet_positions(c, u, m.facets[f]), m.free[f], c.edge_extension, c.offset)
            (p.code == -1 || p.g < -c.max_penetration) && continue
            if p.dist < bestdist
                best = f; bestdist = p.dist; bestg = p.g; bestξ = p.ξ
            end
        end
        if best == 0 || bestg > 0
            # Open. Keep tracking the projection of the node on the nearby master surface:
            # if the node closes during the next step, slip is measured from here.
            s.trial_facet[i] = best
            s.trial_ξ[i] = bestξ
            _open!(s, i, bestg)
            continue
        end
        f = best
        hasstick = s.stick_facet[i] != 0
        fk = hasstick ? s.stick_facet[i] : f
        ξk = s.stick_ξ[i]
        xf = _facet_positions(c, u, m.facets[f])
        xk = _facet_positions(c, u, m.facets[fk])
        kn, kt, μ, free, ext = c.kn[f] * c.weight[i], c.kt[f] * c.weight[i], c.μ, m.free[f], c.edge_extension
        res = nts(xs, xf, xk, ξk, hasstick, kn, kt, μ, free, ext, c.offset, c.smoothing)
        # friction history
        if res.status == SLIP
            s.trial_facet[i] = f
            s.trial_ξ[i] = closest_point(res.xstick, xf)
        elseif hasstick
            s.trial_facet[i] = fk
            s.trial_ξ[i] = ξk
        else
            s.trial_facet[i] = f
            s.trial_ξ[i] = res.ξ
        end
        _record!(s, i, res.status, f, res.g, res.n, res.fn, res.ft)
        # forces
        Nv = shape_values(xf, res.ξ)
        if r !== nothing
            for d in 1:dim
                r[c.dofs[d, node]] -= res.F[d]
                for a in 1:N
                    r[c.dofs[d, m.facets[f][a]]] += Nv[a] * res.F[d]
                end
            end
        end
        # consistent tangent by automatic differentiation of the nodal force vector
        if trip !== nothing
            nodes = (node, m.facets[f]..., m.facets[fk]...)
            x = SVector{M, Float64}(ntuple(k -> (xs, xf..., xk...)[(k - 1) ÷ dim + 1][(k - 1) % dim + 1], Val(M)))
            off = c.offset; sm = c.smoothing
            J = ForwardDiff.jacobian(y -> nts_nodal_forces(y, Val(dim), Val(N), ξk, hasstick, kn, kt, μ, free, ext, off, sm), x)
            for b in 1:M
                jd = c.dofs[(b - 1) % dim + 1, nodes[(b - 1) ÷ dim + 1]]
                for a in 1:(dim * (1 + N))
                    v = J[a, b]
                    v == 0 && continue
                    push!(trip.I, c.dofs[(a - 1) % dim + 1, nodes[(a - 1) ÷ dim + 1]])
                    push!(trip.J, jd)
                    push!(trip.V, -v)
                end
            end
        end
    end
    return
end

# Rigid master --------------------------------------------------------------------------

function _evaluate!(r, c::ContactPair{dim, <:AbstractRigidSurface}, u::AbstractVector, trip::Union{Nothing, Triplets}) where {dim}
    c.evaluations += 1
    m = c.master
    s = c.state
    μ = c.μ
    for (i, node) in enumerate(c.slaves)
        kn, kt = c.kn[1] * c.weight[i], c.kt[1] * c.weight[i]
        xs = _position(c, u, node)
        hasstick = s.stick_facet[i] != 0
        xstick = m.x0 + s.stick_x[i]
        res = ntr(xs, m, xstick, hasstick, kn, kt, μ, c.offset)
        if !res.active || res.g < -c.max_penetration
            s.trial_facet[i] = res.active ? 0 : 1      # open: track the projection
            s.trial_x[i] = res.xstick - m.x0
            _open!(s, i, res.g)
            continue
        end
        s.trial_facet[i] = 1
        s.trial_x[i] = res.xstick - m.x0
        _record!(s, i, res.status, 1, res.g, res.n, res.fn, res.ft)
        if r !== nothing
            for d in 1:dim
                r[c.dofs[d, node]] -= res.F[d]
            end
        end
        if trip !== nothing
            x = SVector{dim, Float64}(Tuple(xs))
            J = ForwardDiff.jacobian(x) do y
                F = ntr(Vec{dim}(Tuple(y)), m, xstick, hasstick, kn, kt, μ, c.offset).F
                SVector{dim}(Tuple(F))
            end
            for b in 1:dim, a in 1:dim
                push!(trip.I, c.dofs[a, node]); push!(trip.J, c.dofs[b, node]); push!(trip.V, -J[a, b])
            end
        end
    end
    return
end

# Public interface -----------------------------------------------------------------------

const Pairs = Union{Tuple{Vararg{ContactPair}}, AbstractVector{<:ContactPair}}

"""
    contact_residual!(r, pair, u)

Add the contact internal forces at displacements `u` to `r` (residual convention
`r = f_int - f_ext`; the contact forces acting on the nodes are subtracted from `r`).
`pair` is a [`ContactPair`](@ref) or a tuple/vector of pairs.

For explicit time integration call this every step, followed by
[`update_contact!(pair)`](@ref update_contact!).
"""
contact_residual!(r::AbstractVector, c::ContactPair, u::AbstractVector) = (_evaluate!(r, c, u, nothing); r)
contact_residual!(r::AbstractVector, cs::Pairs, u::AbstractVector) = (foreach(c -> _evaluate!(r, c, u, nothing), cs); r)

"""
    contact_residual_and_tangent!(r, pair, u) -> Kc

Add the contact internal forces to `r` and return the contact tangent stiffness
`Kc = ∂r_contact/∂u` as a sparse matrix (`ndofs × ndofs`), to be added to the structural
tangent. The tangent is consistent with the penalty/return-mapping algorithm, so Newton
iterations converge quadratically. With friction it is unsymmetric in slip.
"""
function contact_residual_and_tangent!(r::AbstractVector, c::Union{ContactPair, Pairs}, u::AbstractVector)
    trip = Triplets()
    if c isa ContactPair
        _evaluate!(r, c, u, trip)
    else
        foreach(p -> _evaluate!(r, p, u, trip), c)
    end
    return sparse(trip.I, trip.J, trip.V, length(u), length(u))
end

"""
    update_contact!(pair)
    update_contact!(pair, u)

Commit the friction history (stick points) at the end of a converged load step or an
explicit time step. The first form commits the state of the last evaluation; the second
evaluates the contact at `u` first.
"""
function update_contact!(c::ContactPair)
    s = c.state
    copyto!(s.stick_facet, s.trial_facet)
    copyto!(s.stick_ξ, s.trial_ξ)
    copyto!(s.stick_x, s.trial_x)
    return c
end
update_contact!(c::ContactPair, u::AbstractVector) = (_evaluate!(nothing, c, u, nothing); update_contact!(c))
update_contact!(cs::Pairs, args...) = (foreach(c -> update_contact!(c, args...), cs); cs)
