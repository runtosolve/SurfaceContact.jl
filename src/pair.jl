# Contact pairs: a set of slave nodes that may contact one master surface.

"""
    nodal_dofs(dh, field = :u) -> Matrix{Int}

`dofs[d, n]` is the global dof of component `d` of vector field `field` at grid node `n`
(0 where the node does not carry the field). Only vertex nodes are filled.
"""
function nodal_dofs(dh::DofHandler, field::Symbol = :u)
    grid = dh.grid
    dim = Ferrite.getspatialdim(grid)
    dofs = zeros(Int, dim, getnnodes(grid))
    found = false
    for sdh in dh.subdofhandlers
        field in sdh.field_names || continue
        found = true
        r = dof_range(sdh, field)
        for cc in CellIterator(sdh)
            cd = celldofs(cc)
            verts = Ferrite.vertices(getcells(grid, cellid(cc)))
            length(r) >= dim * length(verts) ||
                throw(ArgumentError("field $field must be a vector field with $dim components at each vertex"))
            for (a, node) in enumerate(verts), d in 1:dim
                dofs[d, node] = cd[r[(a - 1) * dim + d]]
            end
        end
    end
    found || throw(ArgumentError("field $field not found in the DofHandler"))
    return dofs
end

mutable struct ContactState{dim, dm}
    # committed friction history (end of the last converged step)
    stick_facet::Vector{Int}                  # 0 = no history (node was not in contact)
    stick_ξ::Vector{Vec{dm, Float64}}         # deformable master: stick point on stick_facet
    stick_x::Vector{Vec{dim, Float64}}        # rigid master: stick point relative to surface.x0
    # trial history from the last evaluation
    trial_facet::Vector{Int}
    trial_ξ::Vector{Vec{dm, Float64}}
    trial_x::Vector{Vec{dim, Float64}}
    # results of the last evaluation
    status::Vector{Int8}
    facet::Vector{Int}
    gap::Vector{Float64}
    normal::Vector{Vec{dim, Float64}}
    normal_force::Vector{Float64}
    friction_force::Vector{Vec{dim, Float64}}
end

function ContactState{dim, dm}(n::Int) where {dim, dm}
    zξ() = fill(zero(Vec{dm, Float64}), n)
    zx() = fill(zero(Vec{dim, Float64}), n)
    return ContactState{dim, dm}(
        zeros(Int, n), zξ(), zx(), zeros(Int, n), zξ(), zx(),
        fill(OPEN, n), zeros(Int, n), fill(Inf, n), zx(), zeros(n), zx()
    )
end

"""
    ContactPair(dh, slave, master; kn, kt = kn, μ = 0.0, kwargs...)

Penalty contact between slave nodes and a master surface.

* `slave`: a [`ContactSurface`](@ref) (its nodes are used) or a collection of node ids.
* `master`: a [`ContactSurface`](@ref), [`RigidPlane`](@ref) or [`RigidSphere`](@ref).
* `kn`: normal interface stiffness (force/length), a number or one value for each master
  facet (see [`penalty_stiffness`](@ref)).
* `kt`: tangential (stick) stiffness, a number or one value for each master facet.
* `μ`: Coulomb friction coefficient. `μ = 0` is frictionless.
* `area_weighted = false`: if `true`, `kn` and `kt` are stiffnesses per unit area
  (penalty parameters ε_N, ε_T of Wriggers 2006) and are multiplied by the tributary
  area of each slave node, which gives a uniform penetration under uniform pressure on
  nonuniform meshes. `slave` must then be a `ContactSurface`. If `false`, `kn` and `kt`
  are nodal spring stiffnesses (Hallquist et al. 1985).

Keyword arguments
* `field = :u`: displacement field in the DofHandler.
* `margin`: search distance. A facet is a candidate for a node when the node is within
  `margin` of the facet's bounding box. Default: half the mean master facet size.
* `max_penetration`: penetrations deeper than this are ignored (default `margin`;
  `Inf` for rigid masters).
* `offset = 0.0`: contact thickness. The master surface is taken this far in front of its
  facets; for shell mid-surfaces use the sum of the two half thicknesses.
* `smoothing = 0.0`: penetration over which the normal force grows quadratically before the
  linear penalty takes over (deformable masters). A small value (a fraction of the expected
  penetration) removes the open/closed chatter of Newton iterations.
* `edge_extension = 0.01`: master facets at a free surface edge are extended by this
  fraction of their size.
* `search_every = 1`: redo the global (bucket) search every this many evaluations.

A slave node is never tested against a facet it belongs to, so `slave` and `master` may
be the same surface (single-surface contact).
"""
mutable struct ContactPair{dim, M, dm}
    slaves::Vector{Int}
    master::M
    X::Vector{Vec{dim, Float64}}
    dofs::Matrix{Int}
    kn::Vector{Float64}
    kt::Vector{Float64}
    weight::Vector{Float64}               # stiffness multiplier of each slave node
    μ::Float64
    margin::Float64
    max_penetration::Float64
    edge_extension::Float64
    offset::Float64
    smoothing::Float64
    search_every::Int
    evaluations::Int
    candidates::Vector{Vector{Int}}
    state::ContactState{dim, dm}
end

_slave_nodes(s::ContactSurface) = copy(s.nodes)
_slave_nodes(s) = sort!(collect(Int, s))

_nfacets(m::ContactSurface) = length(m.facets)
_nfacets(::AbstractRigidSurface) = 1

function _per_facet(k, n, name)
    k isa Number && return fill(Float64(k), n)
    length(k) == n || throw(ArgumentError("$name must be a number or have one value for each master facet ($n)"))
    return collect(Float64, k)
end

function ContactPair(
        dh::DofHandler, slave, master;
        kn, kt = kn, μ::Real = 0.0, area_weighted::Bool = false, field::Symbol = :u,
        margin = nothing, max_penetration = nothing, edge_extension::Real = 0.01, offset::Real = 0.0, smoothing::Real = 0.0, search_every::Int = 1,
    )
    grid = dh.grid
    dim = Ferrite.getspatialdim(grid)
    X = [Vec{dim, Float64}(Tuple(get_node_coordinate(grid, i))) for i in 1:getnnodes(grid)]
    dofs = nodal_dofs(dh, field)
    slaves = _slave_nodes(slave)
    all(n -> all(!iszero, view(dofs, :, n)), slaves) || throw(ArgumentError("every slave node must carry field $field"))
    nf = _nfacets(master)
    if master isa ContactSurface
        all(n -> all(!iszero, view(dofs, :, n)), master.nodes) || throw(ArgumentError("every master node must carry field $field"))
        if margin === nothing
            margin = 0.5 * sum(f -> facet_size(map(n -> X[n], f)), master.facets) / nf
        end
        max_penetration === nothing && (max_penetration = margin)
    else
        margin === nothing && (margin = Inf)
        max_penetration === nothing && (max_penetration = Inf)
    end
    μ >= 0 || throw(ArgumentError("μ must be non-negative"))
    weight = ones(length(slaves))
    if area_weighted
        slave isa ContactSurface || throw(ArgumentError("area_weighted = true needs the slave given as a ContactSurface"))
        area = tributary_areas(slave, X)
        weight = [area[n] for n in slaves]
    end
    return ContactPair{dim, typeof(master), dim - 1}(
        slaves, master, X, dofs, _per_facet(kn, nf, "kn"), _per_facet(kt, nf, "kt"), weight, Float64(μ),
        Float64(margin), Float64(max_penetration), Float64(edge_extension), Float64(offset), Float64(smoothing), search_every, 0,
        [Int[] for _ in slaves], ContactState{dim, dim - 1}(length(slaves))
    )
end

function Base.show(io::IO, c::ContactPair{dim, M}) where {dim, M}
    return print(io, "ContactPair (", dim, "D): ", length(c.slaves), " slave nodes on ", M <: ContactSurface ? "a deformable surface" : nameof(M), ", μ = ", c.μ)
end

"""
    symmetric_pairs(dh, surface_a, surface_b; kn, kwargs...)

Two contact pairs for the symmetric (two-pass) treatment of Hallquist et al. (1985): the
nodes of `surface_a` against `surface_b` and the nodes of `surface_b` against
`surface_a`. `kn` and `kt` may be 2-tuples `(for master b, for master a)`. Note that
where both passes are active the interface stiffness is the sum of the two.
"""
function symmetric_pairs(dh::DofHandler, a::ContactSurface, b::ContactSurface; kn, kt = kn, kwargs...)
    pick(k, i) = k isa Tuple ? k[i] : k
    return (
        ContactPair(dh, a, b; kn = pick(kn, 1), kt = pick(kt, 1), kwargs...),
        ContactPair(dh, b, a; kn = pick(kn, 2), kt = pick(kt, 2), kwargs...),
    )
end

"""
    penalty_stiffness(grid, surface, bulk_modulus; scale = 0.1, thickness = 1.0)

Interface stiffness of each facet of `surface` from Hallquist et al. (1985), as used for
solid elements in LS-DYNA:

    k = scale * K * A² / V

with `K` the bulk modulus, `A` the facet area and `V` the volume of the element behind
the facet. In 2D, `A` and `V` are computed for the given `thickness`. `bulk_modulus` is
a number or a function of the cell id.
"""
function penalty_stiffness(grid::Ferrite.AbstractGrid{dim}, surface::ContactSurface, bulk_modulus; scale::Real = 0.1, thickness::Real = 1.0) where {dim}
    t = dim == 2 ? Float64(thickness) : 1.0
    k = zeros(length(surface.facets))
    for (i, (f, (c, lf))) in enumerate(zip(surface.facets, surface.owners))
        lf == 0 && throw(ArgumentError("penalty_stiffness needs a surface made from solid element facets"))
        cell = getcells(grid, c)
        ip = Ferrite.geometric_interpolation(typeof(cell))
        cv = CellValues(QuadratureRule{Ferrite.getrefshape(ip)}(2), ip, ip)
        reinit!(cv, getcoordinates(grid, c))
        V = sum(q -> getdetJdV(cv, q), 1:getnquadpoints(cv)) * t
        A = facet_area(_reference_coords(grid, f)) * t
        K = bulk_modulus isa Number ? bulk_modulus : bulk_modulus(c)
        k[i] = scale * K * A^2 / V
    end
    return k
end

"""
    tributary_areas(surface, X) -> Dict(node => area)

Area of the surface tributary to each of its nodes (facet area shared equally by the
facet nodes), for nodal coordinates `X`. Lengths per unit thickness in 2D.
"""
function tributary_areas(surface::ContactSurface{N}, X::Vector{<:Vec}) where {N}
    area = Dict{Int, Float64}()
    for f in surface.facets
        A = facet_area(map(n -> X[n], f)) / N
        for n in f
            area[n] = get(area, n, 0.0) + A
        end
    end
    return area
end
tributary_areas(surface::ContactSurface, grid::Ferrite.AbstractGrid{dim}) where {dim} =
    tributary_areas(surface, [Vec{dim, Float64}(Tuple(get_node_coordinate(grid, i))) for i in 1:getnnodes(grid)])

# Accessors -------------------------------------------------------------------------------

"Slave node ids of the pair; the per-node result vectors follow this order."
slave_nodes(c::ContactPair) = c.slaves
"Status of each slave node at the last evaluation: `OPEN`, `STICK` or `SLIP`."
contact_status(c::ContactPair) = c.state.status
"Gap of each slave node at the last evaluation (negative = penetration, `Inf` = no master found)."
contact_gaps(c::ContactPair) = c.state.gap
"Normal contact force magnitude on each slave node at the last evaluation."
contact_normal_forces(c::ContactPair) = c.state.normal_force
"Friction force vector on each slave node at the last evaluation."
contact_friction_forces(c::ContactPair) = c.state.friction_force

"""
    contact_resultant(pair)

Total contact force acting on the slave nodes at the last evaluation. The force on the
master surface is its opposite.
"""
function contact_resultant(c::ContactPair{dim}) where {dim}
    s = c.state
    R = zero(Vec{dim, Float64})
    for i in eachindex(c.slaves)
        s.status[i] == OPEN && continue
        R += s.normal_force[i] * s.normal[i] + s.friction_force[i]
    end
    return R
end

"""
    reset_contact!(pair)

Forget the friction history and the search state.
"""
function reset_contact!(c::ContactPair)
    fill!(c.state.stick_facet, 0); fill!(c.state.trial_facet, 0)
    fill!(c.state.status, OPEN); fill!(c.state.gap, Inf)
    c.evaluations = 0
    return c
end
