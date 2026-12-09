# Two elastic blocks (plane strain). The upper block is pressed onto the lower block and
# then slid across it with Coulomb friction. Implicit (Newton) solution.
#
# Run from the package directory with an environment that has SurfaceContact, Ferrite:
#   julia --project=. examples/sliding_blocks.jl

using SurfaceContact, Ferrite, LinearAlgebra, SparseArrays
include(joinpath(@__DIR__, "..", "test", "fe_utils.jl"))   # elastic_stiffness, newton!, merge_grids

E, ν, μ = 1000.0, 0.3, 0.25

# one grid holding both bodies
lower = generate_grid(Quadrilateral, (18, 6), Vec(-1.0, 0.0), Vec(2.0, 1.0))
upper = generate_grid(Quadrilateral, (8, 4), Vec(0.0, 1.0), Vec(1.0, 1.5))
grid = merge_grids(lower, upper)            # facet sets "lower_top", "upper_bottom", ...
dh = make_dh(grid)                          # vector field :u
K = elastic_stiffness(dh, E, ν)

# contact: nodes of the upper block's bottom against the top of the lower block
slave = ContactSurface(grid, "upper_bottom")
master = ContactSurface(grid, "lower_top")
pair = ContactPair(dh, slave, master; kn = 2.0e5, kt = 2.0e5, μ = μ, area_weighted = true)

ch = ConstraintHandler(dh)
add!(ch, Dirichlet(:u, getfacetset(grid, "lower_bottom"), (x, t) -> zero(Vec{2}), [1, 2]))
add!(ch, Dirichlet(:u, getfacetset(grid, "upper_top"), (x, t) -> Vec(0.05 * max(t - 1, 0.0), -0.002 * min(t, 1.0)), [1, 2]))
close!(ch)

u = zeros(ndofs(dh))
fext = zeros(ndofs(dh))
println(" step   slide    N        T        T/N     slip nodes  Newton its")
for t in 1.0:0.5:6.0
    update!(ch, t)
    hist = newton!(u, K, fext, ch, pair)    # assembles contact, commits friction state
    R = contact_resultant(pair)             # force on the upper block
    nslip = count(==(SLIP), contact_status(pair))
    println(
        lpad(t, 5), "  ", rpad(round(0.05 * max(t - 1, 0); digits = 3), 7), "  ", rpad(round(R[2]; digits = 4), 8), " ",
        rpad(round(-R[1]; digits = 4), 8), " ", rpad(round(-R[1] / R[2]; digits = 4), 8), "  ", lpad(nslip, 4), "       ", lpad(length(hist), 3)
    )
end
