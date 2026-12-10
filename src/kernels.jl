# Contact force kernels for one slave node.
#
# Normal contact (Hallquist et al. 1985; Wriggers 2006): an interface
# spring of stiffness kn resists the penetration -g of the slave node through the master
# surface, f_N = kn * <-g>, directed along the master normal.
#
# Friction (Hallquist et al. 1985; Wriggers 2006): Coulomb
# friction, regularized by a tangential spring of stiffness kt, with the elastic-plastic
# analogy. The spring connects the slave node to a "stick point" that is attached to the
# master surface (stored as a facet and parametric coordinates, so that it follows the
# master through arbitrary motion). The trial friction force is
#     f_T,trial = -kt * P (x_s - x_stick),      P = I - n ⊗ n
# and the return mapping limits it to the Coulomb cone,
#     |f_T,trial| <= μ f_N :  stick, f_T = f_T,trial
#     otherwise             :  slip,  f_T = μ f_N f_T,trial / |f_T,trial|
# In slip the stick point is dragged along the surface so the spring stays at its limit.
# While a node is open but near the master surface, its stick point follows its
# projection, so for a node that closes during a step the slip is measured from where
# it was at the start of the step (Hallquist's fⁿ = 0, Δe = motion during the step).
# This is the total (path-independent within a step) form of Hallquist's incremental
# update f* = fⁿ - kt Δe followed by scaling to the friction limit.

@inline function _friction(xs, n, xc, fn, xstick, hasstick::Bool, kt, μ)
    T = typeof(fn)
    ft = zero(xs)
    status = STICK
    xnew = xc
    if hasstick && μ > 0 && kt > 0
        e = xs - xstick
        gT = e - (e ⋅ n) * n
        trial2 = kt * kt * (gT ⋅ gT)
        limit = μ * fn
        if _val(trial2) <= _val(limit)^2
            ft = -kt * gT
            xnew = xstick
        else
            scale = limit / sqrt(trial2)          # < 1
            ft = -(kt * scale) * gT
            xnew = xc - scale * gT
            status = SLIP
        end
    end
    return ft::typeof(xs), status, xnew
end

"""
Forces on a slave node in contact with a deformable facet.

`xs` slave position, `xf` positions of the facet in contact, `xk` positions of the facet
that carries the stick point, `ξk` its parametric coordinates on that facet.
"""
@inline function nts(xs::Vec{dim, T}, xf::NTuple{N, Vec{dim, T}}, xk::NTuple{N, Vec{dim, T}}, ξk,
        hasstick::Bool, kn, kt, μ, free, edge_extension, offset = 0.0, smoothing = 0.0) where {dim, T, N}
    p = project(xs, xf, free, edge_extension, offset)
    if p.code != 1
        return (active = false, F = zero(xs), ξ = p.ξ, g = p.g, n = p.n, fn = zero(T), ft = zero(xs), status = OPEN, xstick = p.xc)
    end
    # optional C1 transition: quadratic over the first `smoothing` of penetration, then linear
    fn = (smoothing > 0 && _val(p.g) > -smoothing) ? kn * p.g * p.g / (2 * smoothing) : -kn * (p.g + smoothing / 2)
    xstick = hasstick ? interpolate(xk, ξk) : p.xc
    ft, status, xnew = _friction(xs, p.n, p.xc, fn, xstick, hasstick, kt, μ)
    return (active = true, F = fn * p.n + ft, ξ = p.ξ, g = p.g, n = p.n, fn = fn, ft = ft, status = status, xstick = xnew)
end

# Nodal force vector [slave; facet nodes; stick-facet nodes] as a function of the stacked
# nodal positions, for automatic differentiation (consistent tangent).
@inline function nts_nodal_forces(x::SVector{M, T}, ::Val{dim}, ::Val{N}, ξk, hasstick, kn, kt, μ, free, edge_extension, offset = 0.0, smoothing = 0.0) where {M, T, dim, N}
    xs = Vec{dim, T}(d -> x[d])
    xf = ntuple(a -> Vec{dim, T}(d -> x[a * dim + d]), Val(N))
    xk = ntuple(a -> Vec{dim, T}(d -> x[(N + a) * dim + d]), Val(N))
    r = nts(xs, xf, xk, ξk, hasstick, kn, kt, μ, free, edge_extension, offset, smoothing)
    Nv = shape_values(xf, r.ξ)
    return SVector{M, T}(
        ntuple(Val(M)) do i
            a = (i - 1) ÷ dim
            d = (i - 1) % dim + 1
            a == 0 ? r.F[d] : (a <= N ? -Nv[a] * r.F[d] : zero(T))
        end
    )
end

"Forces on a slave node in contact with a rigid surface. `xstick` is the stick point."
@inline function ntr(xs::Vec{dim, T}, surface::AbstractRigidSurface{dim}, xstick, hasstick::Bool, kn, kt, μ, offset = 0.0) where {dim, T}
    g, n = gap_normal(surface, xs)
    g -= offset
    xc = xs - g * n
    if _val(g) > 0
        return (active = false, F = zero(xs), g = g, n = n, fn = zero(T), ft = zero(xs), status = OPEN, xstick = xc)
    end
    fn = -kn * g
    xst = hasstick ? one(T) * xstick : xc
    ft, status, xnew = _friction(xs, n, xc, fn, xst, hasstick, kt, μ)
    return (active = true, F = fn * n + ft, g = g, n = n, fn = fn, ft = ft, status = status, xstick = xnew)
end
