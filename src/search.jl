# Global search: bucket sort of the master facets (Hallquist et al. 1985; Benson and
# Hallquist 1990). Each slave node gets the list of master facets whose bounding box,
# enlarged by the search margin, contains it. The local search (closest-point projection
# onto each candidate) is done at every evaluation.

@inline function _position(c::ContactPair{dim}, u::AbstractVector{T}, n::Int) where {dim, T}
    return Vec{dim, T}(d -> c.X[n][d] + u[c.dofs[d, n]])
end

@inline _facet_positions(c::ContactPair, u, f::NTuple{N, Int}) where {N} = ntuple(a -> _position(c, u, f[a]), Val(N))

function update_candidates!(c::ContactPair{dim, <:ContactSurface}, u::AbstractVector) where {dim}
    facets = c.master.facets
    lo = Vector{NTuple{dim, Float64}}(undef, length(facets))
    hi = similar(lo)
    h = 0.0
    for (i, f) in enumerate(facets)
        x = _facet_positions(c, u, f)
        lo[i] = ntuple(d -> minimum(p -> _val(p[d]), x) - c.margin - c.offset, Val(dim))
        hi[i] = ntuple(d -> maximum(p -> _val(p[d]), x) + c.margin + c.offset, Val(dim))
        h = max(h, maximum(hi[i] .- lo[i]))
    end
    key(p) = ntuple(d -> floor(Int, p[d] / h), Val(dim))
    buckets = Dict{NTuple{dim, Int}, Vector{Int}}()
    for i in eachindex(facets)
        klo, khi = key(lo[i]), key(hi[i])
        for k in Iterators.product(ntuple(d -> klo[d]:khi[d], Val(dim))...)
            push!(get!(() -> Int[], buckets, k), i)
        end
    end
    for (j, s) in enumerate(c.slaves)
        cand = empty!(c.candidates[j])
        x = _position(c, u, s)
        xv = ntuple(d -> _val(x[d]), Val(dim))
        list = get(buckets, key(xv), nothing)
        list === nothing && continue
        for i in list
            s in facets[i] && continue
            all(d -> lo[i][d] <= xv[d] <= hi[i][d], 1:dim) && push!(cand, i)
        end
    end
    return c
end

update_candidates!(c::ContactPair{dim, <:AbstractRigidSurface}, u) where {dim} = c
