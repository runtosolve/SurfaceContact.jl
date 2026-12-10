# Facet geometry: shape functions, normals, and closest-point projection.
#
# A facet is a tuple of current nodal positions. Three facet types are supported:
#   2-node line segment in 2D      (parametric coordinate ξ ∈ [-1, 1])
#   3-node triangle in 3D          (ξ = (ξ1, ξ2), barycentric, N = (1-ξ1-ξ2, ξ1, ξ2))
#   4-node bilinear quad in 3D     (ξ ∈ [-1, 1]²)
# Node order is such that the normal points out of the body that owns the facet.
#
# Everything here is generic in the number type so that ForwardDiff can differentiate
# through the projection.

const Seg{T} = NTuple{2, Vec{2, T}}
const Tri{T} = NTuple{3, Vec{3, T}}
const Quad{T} = NTuple{4, Vec{3, T}}

@inline _val(x) = ForwardDiff.value(x)

@inline shape_values(::Seg, ξ::Vec{1}) = ((1 - ξ[1]) / 2, (1 + ξ[1]) / 2)
@inline shape_values(::Tri, ξ::Vec{2}) = (1 - ξ[1] - ξ[2], ξ[1], ξ[2])
@inline function shape_values(::Quad, ξ::Vec{2})
    a, b = ξ[1], ξ[2]
    return ((1 - a) * (1 - b) / 4, (1 + a) * (1 - b) / 4, (1 + a) * (1 + b) / 4, (1 - a) * (1 + b) / 4)
end

@inline function interpolate(x::NTuple{N}, ξ) where {N}
    Nv = shape_values(x, ξ)
    p = Nv[1] * x[1]
    for a in 2:N
        p += Nv[a] * x[a]
    end
    return p
end

"Unit outward normal of the facet at ξ."
@inline function facet_normal(x::Seg, ξ)
    t = x[2] - x[1]
    return Vec((t[2], -t[1])) / norm(t)
end
@inline function facet_normal(x::Tri, ξ)
    n = (x[2] - x[1]) × (x[3] - x[1])
    return n / norm(n)
end
@inline function _quad_tangents(x::Quad, ξ)
    a, b = ξ[1], ξ[2]
    a1 = ((1 - b) * (x[2] - x[1]) + (1 + b) * (x[3] - x[4])) / 4
    a2 = ((1 - a) * (x[4] - x[1]) + (1 + a) * (x[3] - x[2])) / 4
    return a1, a2
end
@inline function facet_normal(x::Quad, ξ)
    a1, a2 = _quad_tangents(x, ξ)
    n = a1 × a2
    return n / norm(n)
end

"Characteristic facet length used for tolerances."
@inline facet_size(x::NTuple) = norm(x[2] - x[1])

"Facet area (length in 2D, per unit thickness)."
facet_area(x::Seg) = norm(x[2] - x[1])
facet_area(x::Tri) = norm((x[2] - x[1]) × (x[3] - x[1])) / 2
facet_area(x::Quad) = (norm((x[2] - x[1]) × (x[3] - x[1])) + norm((x[3] - x[1]) × (x[4] - x[1]))) / 2

"""
    closest_point(xs, x) -> ξ

Parametric coordinates of the point on facet `x` closest to `xs`. The result is
restricted to the facet, so a point that projects outside it is mapped to the nearest
point on the facet boundary.
"""
function closest_point(xs::Vec{2, T}, x::Seg{T}) where {T}
    t = x[2] - x[1]
    s = ((xs - x[1]) ⋅ t) / (t ⋅ t)
    _val(s) <= 0 && return Vec{1, T}((-one(T),))
    _val(s) >= 1 && return Vec{1, T}((one(T),))
    return Vec{1, T}((2s - 1,))
end

# Closest point on a triangle, by Voronoi region (Ericson, Real-Time Collision Detection).
function closest_point(p::Vec{3, T}, x::Tri{T}) where {T}
    a, b, c = x
    z, o = zero(T), one(T)
    ab = b - a; ac = c - a; ap = p - a
    d1 = ab ⋅ ap; d2 = ac ⋅ ap
    (_val(d1) <= 0 && _val(d2) <= 0) && return Vec{2, T}((z, z))
    bp = p - b
    d3 = ab ⋅ bp; d4 = ac ⋅ bp
    (_val(d3) >= 0 && _val(d4) <= _val(d3)) && return Vec{2, T}((o, z))
    vc = d1 * d4 - d3 * d2
    if _val(vc) <= 0 && _val(d1) >= 0 && _val(d3) <= 0
        return Vec{2, T}((d1 / (d1 - d3), z))
    end
    cp = p - c
    d5 = ab ⋅ cp; d6 = ac ⋅ cp
    (_val(d6) >= 0 && _val(d5) <= _val(d6)) && return Vec{2, T}((z, o))
    vb = d5 * d2 - d1 * d6
    if _val(vb) <= 0 && _val(d2) >= 0 && _val(d6) <= 0
        return Vec{2, T}((z, d2 / (d2 - d6)))
    end
    va = d3 * d6 - d5 * d4
    if _val(va) <= 0 && _val(d4 - d3) >= 0 && _val(d5 - d6) >= 0
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return Vec{2, T}((1 - w, w))
    end
    denom = 1 / (va + vb + vc)
    return Vec{2, T}((vb * denom, vc * denom))
end

# Closest point on a bilinear quad: Newton iteration on the squared distance with the
# box constraint ξ ∈ [-1, 1]² enforced by an active set. After the values converge,
# two more iterations are run so that dual-number derivatives converge as well.
function closest_point(xs::Vec{3, T}, x::Quad{T}) where {T}
    ξ1 = zero(T); ξ2 = zero(T)
    a12 = (x[1] - x[2] + x[3] - x[4]) / 4
    extra = 0
    for _ in 1:50
        ξ = Vec{2, T}((ξ1, ξ2))
        a1, a2 = _quad_tangents(x, ξ)
        d = xs - interpolate(x, ξ)
        g1 = -(d ⋅ a1); g2 = -(d ⋅ a2)
        H11 = a1 ⋅ a1; H22 = a2 ⋅ a2; H12 = a1 ⋅ a2 - d ⋅ a12
        fix1 = (_val(ξ1) <= -1 && _val(g1) > 0) || (_val(ξ1) >= 1 && _val(g1) < 0)
        fix2 = (_val(ξ2) <= -1 && _val(g2) > 0) || (_val(ξ2) >= 1 && _val(g2) < 0)
        Δ1 = zero(T); Δ2 = zero(T)
        if !fix1 && !fix2
            det = H11 * H22 - H12 * H12
            if _val(det) <= 1.0e-12 * _val(H11) * _val(H22)
                H12 = a1 ⋅ a2            # fall back to Gauss-Newton
                det = H11 * H22 - H12 * H12
            end
            Δ1 = -(H22 * g1 - H12 * g2) / det
            Δ2 = -(H11 * g2 - H12 * g1) / det
        elseif !fix1
            Δ1 = -g1 / H11
        elseif !fix2
            Δ2 = -g2 / H22
        end
        n1 = ξ1 + Δ1; n2 = ξ2 + Δ2
        n1 = _val(n1) > 1 ? one(T) : (_val(n1) < -1 ? -one(T) : n1)
        n2 = _val(n2) > 1 ? one(T) : (_val(n2) < -1 ? -one(T) : n2)
        change = abs(_val(n1) - _val(ξ1)) + abs(_val(n2) - _val(ξ2))
        ξ1, ξ2 = n1, n2
        if change < 1.0e-13
            extra += 1
            extra > 2 && break
        end
    end
    return Vec{2, T}((ξ1, ξ2))
end

# Is the (boundary) point ξ on an edge of the facet that is a free edge of the surface?
# `free[e]` flags local edge e. In 2D the "edges" are the two end nodes.
@inline function on_free_edge(ξ::Vec{1}, free::NTuple{2, Bool}, tol = 1.0e-10)
    return (free[1] && _val(ξ[1]) <= -1 + tol) || (free[2] && _val(ξ[1]) >= 1 - tol)
end
@inline function on_free_edge(ξ::Vec{2}, free::NTuple{3, Bool}, tol = 1.0e-10)
    a, b = _val(ξ[1]), _val(ξ[2])
    return (free[1] && b <= tol) || (free[2] && 1 - a - b <= tol) || (free[3] && a <= tol)
end
@inline function on_free_edge(ξ::Vec{2}, free::NTuple{4, Bool}, tol = 1.0e-10)
    a, b = _val(ξ[1]), _val(ξ[2])
    return (free[1] && b <= -1 + tol) || (free[2] && a >= 1 - tol) ||
        (free[3] && b >= 1 - tol) || (free[4] && a <= -1 + tol)
end

const OPEN = Int8(0)
const STICK = Int8(1)
const SLIP = Int8(2)

"""
    project(xs, x, free, edge_extension)

Project slave point `xs` onto facet `x` and return the gap and contact normal.

* If the projection falls inside the facet (or within `edge_extension` × facet size of
  its boundary), the gap is measured along the facet normal.
* If it falls outside and the point is behind the facet, the point is in the wedge
  behind a concave edge of the surface. The gap is then the (negative) distance to the
  edge, unless the edge is a free edge of the surface, in which case the facet is
  rejected (`code = -1`).

`offset` is the contact thickness: the surface is taken `offset` in front of the facet
(for shells, the sum of the half thicknesses of the two sheets), so the gap is the distance
along the normal minus `offset`.

`code` is 1 for contact (gap ≤ 0; a zero gap is closed, so bodies that start out
touching are coupled), 0 for an open gap, -1 for rejected.
"""
@inline function project(xs::Vec{dim, T}, x::NTuple{N, Vec{dim, T}}, free::NTuple{N, Bool}, edge_extension, offset = 0.0) where {dim, T, N}
    ξ = closest_point(xs, x)
    xc = interpolate(x, ξ)
    nf = facet_normal(x, ξ)
    d = xs - xc
    gn0 = d ⋅ nf
    dt = d - gn0 * nf
    gn = gn0 - offset
    off = _val(dt ⋅ dt) > (edge_extension * _val(facet_size(x)))^2
    if !off
        return (code = _val(gn) <= 0 ? 1 : 0, ξ = ξ, g = gn, n = nf, xc = xc, dist = abs(gn))
    end
    dist = norm(d)
    if _val(gn0) > 0
        # in front of the surface, beyond the facet: rounded edge of radius `offset`
        return (code = _val(dist) <= offset ? 1 : 0, ξ = ξ, g = dist - offset, n = d / dist, xc = xc, dist = dist)
    elseif on_free_edge(ξ, free)
        return (code = -1, ξ = ξ, g = -dist, n = -d / dist, xc = xc, dist = dist)
    else
        return (code = 1, ξ = ξ, g = -dist, n = -d / dist, xc = xc, dist = dist)
    end
end
