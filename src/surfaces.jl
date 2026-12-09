# Contact surfaces: deformable surfaces taken from a Ferrite grid, and rigid surfaces.

"""
    ContactSurface(grid, facetset)
    ContactSurface(grid, "facetset name")

A deformable contact surface made of the facets in a Ferrite facet set. All facets must
be of one type: 2-node lines (2D grids), 3-node triangles or 4-node quadrilaterals
(3D grids). For higher-order cells only the vertex nodes are used.

Facet node order is fixed at construction so that normals point out of the owning cell.
"""
struct ContactSurface{N}
    facets::Vector{NTuple{N, Int}}        # node ids, outward-normal ordering
    free::Vector{NTuple{N, Bool}}         # free-edge flag for each local edge
    owners::Vector{Tuple{Int, Int}}       # (cell, local facet); local facet 0 for shells
    nodes::Vector{Int}                    # unique node ids on the surface
end

Base.show(io::IO, s::ContactSurface{N}) where {N} =
    print(io, "ContactSurface with ", length(s.facets), " ", N, "-node facets and ", length(s.nodes), " nodes")

_local_edges(f::NTuple{2, Int}) = ((f[1],), (f[2],))
_local_edges(f::NTuple{N, Int}) where {N} = ntuple(i -> minmax(f[i], f[mod1(i + 1, N)]), Val(N))

function _free_edges(facets::Vector{NTuple{N, Int}}) where {N}
    count = Dict{Any, Int}()
    for f in facets, e in _local_edges(f)
        count[e] = get(count, e, 0) + 1
    end
    return [map(e -> count[e] == 1, _local_edges(f)) for f in facets]
end

function _reference_coords(grid::Ferrite.AbstractGrid{dim}, f::NTuple{N, Int}) where {dim, N}
    return ntuple(a -> Vec{dim, Float64}(Tuple(get_node_coordinate(grid, f[a]))), Val(N))
end

ContactSurface(grid::Ferrite.AbstractGrid, name::AbstractString) = ContactSurface(grid, getfacetset(grid, name))

function ContactSurface(grid::Ferrite.AbstractGrid{dim}, facetset) where {dim}
    isempty(facetset) && throw(ArgumentError("facet set is empty"))
    idx = sort!(collect(Tuple(fi.idx) for fi in facetset))
    N = length(Ferrite.facets(getcells(grid, idx[1][1]))[idx[1][2]])
    (dim == 2 && N == 2) || (dim == 3 && N in (3, 4)) ||
        throw(ArgumentError("unsupported facet type: $N-node facets in a $(dim)D grid"))
    facets = NTuple{N, Int}[]
    for (c, lf) in idx
        cell = getcells(grid, c)
        fn = Ferrite.facets(cell)[lf]
        length(fn) == N || throw(ArgumentError("all facets of a ContactSurface must be of one type"))
        f = NTuple{N, Int}(fn)
        # orient the facet so its normal points away from the owning cell
        x = _reference_coords(grid, f)
        verts = Ferrite.vertices(cell)
        centroid = sum(v -> Vec{dim, Float64}(Tuple(get_node_coordinate(grid, v))), verts) / length(verts)
        mid = sum(x) / N
        ξ0 = N == 2 ? Vec{1}((0.0,)) : (N == 3 ? Vec{2}((1 / 3, 1 / 3)) : Vec{2}((0.0, 0.0)))
        if facet_normal(x, ξ0) ⋅ (mid - centroid) < 0
            f = reverse(f)
        end
        push!(facets, f)
    end
    return ContactSurface{N}(facets, _free_edges(facets), idx, sort!(unique!(collect(Iterators.flatten(facets)))))
end

"""
    shell_surface(grid, cellset; flip = false)

Contact surface made of the cells themselves, for shell (or 2D beam/line) meshes
embedded in space. The contact side is the side the cell normal points to; `flip = true`
selects the other side. Contact on both sides needs two surfaces.
"""
function shell_surface(grid::Ferrite.AbstractGrid{dim}, cellset; flip::Bool = false) where {dim}
    cellset isa AbstractString && (cellset = getcellset(grid, cellset))
    cells = sort!(collect(cellset))
    N = length(Ferrite.vertices(getcells(grid, cells[1])))
    (dim == 2 && N == 2) || (dim == 3 && N in (3, 4)) ||
        throw(ArgumentError("unsupported shell cell: $N vertices in a $(dim)D grid"))
    facets = NTuple{N, Int}[]
    for c in cells
        v = Ferrite.vertices(getcells(grid, c))
        length(v) == N || throw(ArgumentError("all cells of a shell surface must be of one type"))
        push!(facets, flip ? reverse(NTuple{N, Int}(v)) : NTuple{N, Int}(v))
    end
    return ContactSurface{N}(facets, _free_edges(facets), [(c, 0) for c in cells], sort!(unique!(collect(Iterators.flatten(facets)))))
end

# ---------------------------------------------------------------------------------------
# Rigid surfaces
# ---------------------------------------------------------------------------------------

abstract type AbstractRigidSurface{dim} end

"""
    RigidPlane(point, normal)

Rigid flat surface (a rigid wall) through `point`. `normal` points toward the side the
deformable body is on. Move it with [`move!`](@ref).
"""
mutable struct RigidPlane{dim} <: AbstractRigidSurface{dim}
    x0::Vec{dim, Float64}
    n::Vec{dim, Float64}
    function RigidPlane(x0, n)
        dim = length(x0)
        nv = Vec{dim, Float64}(Tuple(n))
        return new{dim}(Vec{dim, Float64}(Tuple(x0)), nv / norm(nv))
    end
end

"""
    RigidSphere(center, radius)

Rigid sphere in 3D, or rigid circle (a cylinder in plane strain) in 2D. Bodies contact
its outside. Move it with [`move!`](@ref).
"""
mutable struct RigidSphere{dim} <: AbstractRigidSurface{dim}
    x0::Vec{dim, Float64}
    R::Float64
    RigidSphere(x0, R) = new{length(x0)}(Vec{length(x0), Float64}(Tuple(x0)), Float64(R))
end

"""
    move!(surface, x0)

Move a rigid surface so that its reference point (plane point or sphere center) is at
`x0`. Friction stick points move with the surface.
"""
move!(s::AbstractRigidSurface{dim}, x0) where {dim} = (s.x0 = Vec{dim, Float64}(Tuple(x0)); s)

@inline gap_normal(s::RigidPlane, x::Vec) = ((x - s.x0) ⋅ s.n, one(eltype(x)) * s.n)
@inline function gap_normal(s::RigidSphere, x::Vec)
    r = x - s.x0
    ρ = norm(r)
    return (ρ - s.R, r / ρ)
end
