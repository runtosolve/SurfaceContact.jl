# 3D verification: quadrilateral facets (hexahedra), triangular facets (tetrahedra),
# and shell surfaces.

function two_blocks_3d(celltype, nlower, nupper; lower_xy = (0.0, 1.0), h = 1.0)
    a, b = lower_xy
    g1 = generate_grid(celltype, nlower, Vec(a, a, 0.0), Vec(b, b, 1.0))
    g2 = generate_grid(celltype, nupper, Vec(0.0, 0.0, 1.0), Vec(1.0, 1.0, 1.0 + h))
    return merge_grids(g1, g2)
end

@testset "contact patch test (3D, $celltype)" for celltype in (Hexahedron, Tetrahedron)
    E, ν, p, εN = 1000.0, 0.3, 5.0, 1.0e5
    grid = two_blocks_3d(celltype, (3, 3, 2), (3, 3, 2))
    dh = make_dh(grid)
    K = elastic_stiffness(dh, E, ν)
    lower, upper = ContactSurface(grid, "lower_top"), ContactSurface(grid, "upper_bottom")
    @test length(first(lower.facets)) == (celltype == Hexahedron ? 4 : 3)
    pair = ContactPair(dh, upper, lower; kn = εN, area_weighted = true)
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(grid, "lower_bottom"), (x, t) -> 0.0, 3))
    add!(ch, Dirichlet(:u, union(getfacetset(grid, "lower_left"), getfacetset(grid, "upper_left")), (x, t) -> 0.0, 1))
    add!(ch, Dirichlet(:u, union(getfacetset(grid, "lower_front"), getfacetset(grid, "upper_front")), (x, t) -> 0.0, 2))
    close!(ch); update!(ch, 0.0)
    nd = nodal_dofs(dh)
    top = ContactSurface(grid, "upper_top")
    fext = zeros(ndofs(dh))
    for (n, A) in tributary_areas(top, grid)
        fext[nd[3, n]] = -p * A
    end
    u = zeros(ndofs(dh))
    hist = newton!(u, K, fext, ch, pair)
    @test length(hist) <= 4
    @test contact_resultant(pair) ≈ Vec(0.0, 0.0, p) atol = 1.0e-8
    if celltype == Hexahedron
        # uniform uniaxial stress σzz = -p is reproduced exactly
        pen = p / εN
        @test all(g -> isapprox(g, -pen; rtol = 1.0e-8), contact_gaps(pair))
        for n in 1:getnnodes(grid)
            X = get_node_coordinate(grid, n)
            uz = -p / E * X[3] - (n > getnnodes(grid) ÷ 2 ? pen : 0.0)
            @test u[nd[:, n]] ≈ [ν * p / E * X[1], ν * p / E * X[2], uz] atol = 1.0e-10
        end
    else
        # the lumped (tributary) load and nodal areas are not exactly consistent on a
        # triangulated surface; the top still moves down uniformly within a few percent
        uz = [u[nd[3, n]] for n in top.nodes]
        exact = -p / E * 2.0 - p / εN
        @test maximum(abs.(uz .- exact)) / abs(exact) < 0.05
    end
end

@testset "block dragged obliquely on a rigid plane (3D)" begin
    E, ν, μ = 1000.0, 0.3, 0.4
    grid = generate_grid(Hexahedron, (3, 3, 2), Vec(0.0, 0.0, 0.0), Vec(1.0, 1.0, 0.5))
    dh = make_dh(grid)
    K = elastic_stiffness(dh, E, ν)
    pair = ContactPair(dh, ContactSurface(grid, "bottom"), RigidPlane((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)); kn = 1.0e6, kt = 1.0e5, μ, area_weighted = true)
    dir = Vec(cosd(30), sind(30), 0.0)
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(grid, "top"), (x, t) -> Vec(0.0, 0.0, -0.002 * min(t, 1.0)) + 0.01 * max(t - 1, 0.0) * dir, [1, 2, 3]))
    close!(ch)
    u = zeros(ndofs(dh)); fext = zeros(ndofs(dh))
    for t in 1.0:0.25:3.0
        update!(ch, t)
        hist = newton!(u, K, fext, ch, pair)
        @test length(hist) <= 12
    end
    R = contact_resultant(pair)
    T = R - R[3] * Vec(0.0, 0.0, 1.0)
    @test all(==(SLIP), contact_status(pair))
    @test norm(T) ≈ μ * R[3] rtol = 1.0e-4            # nodes slide in (nearly) one direction
    @test T / norm(T) ≈ -dir atol = 1.0e-3            # friction opposes the motion
    fn = contact_normal_forces(pair); ft = contact_friction_forces(pair)
    @test all(i -> norm(ft[i]) ≈ μ * fn[i], eachindex(fn))
end

@testset "deformable-deformable sliding with friction (3D, $celltype)" for celltype in (Hexahedron, Tetrahedron)
    E, ν, μ = 1000.0, 0.3, 0.25
    grid = two_blocks_3d(celltype, (4, 4, 2), (3, 3, 1); lower_xy = (-0.5, 1.5), h = 0.5)
    dh = make_dh(grid)
    K = elastic_stiffness(dh, E, ν)
    lower, upper = ContactSurface(grid, "lower_top"), ContactSurface(grid, "upper_bottom")
    pair = ContactPair(dh, upper, lower; kn = 2.0e5, kt = 2.0e5, μ, area_weighted = true)
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(grid, "lower_bottom"), (x, t) -> zero(Vec{3}), [1, 2, 3]))
    add!(ch, Dirichlet(:u, getfacetset(grid, "upper_top"), (x, t) -> Vec(0.06 * max(t - 1, 0.0), 0.02 * max(t - 1, 0.0), -0.002 * min(t, 1.0)), [1, 2, 3]))
    close!(ch)
    u = zeros(ndofs(dh)); fext = zeros(ndofs(dh))
    nd = nodal_dofs(dh)
    base = facet_nodes(grid, "lower_bottom")
    for t in 1.0:1.0:7.0                        # slides 0.38, across lower facets (size 0.5)
        update!(ch, t)
        t == 4 && @test tangent_error(pair, u .+ 1.0e-5 .* sin.(1:ndofs(dh)); h = 1.0e-8) < 1.0e-5   # tangent with nodes in stick, slip and open
        hist = newton!(u, K, fext, ch, pair)
        @test length(hist) <= 15
        react = K * u
        Rb = Vec{3}(d -> sum(react[nd[d, base]]))           # support reactions of the lower block
        R = contact_resultant(pair)
        @test R ≈ Rb atol = 1.0e-6                           # equilibrium through the interface
        fn = contact_normal_forces(pair); ft = contact_friction_forces(pair)
        @test all(i -> norm(ft[i]) <= μ * fn[i] * (1 + 1.0e-10), eachindex(fn))
        if t >= 2
            @test all(!=(STICK), contact_status(pair))
            @test hypot(Rb[1], Rb[2]) / Rb[3] ≈ μ rtol = 5.0e-3
            @test Rb[2] / Rb[1] ≈ 1 / 3 rtol = 0.02          # friction along the slide direction
        end
    end
    @test length(unique(pair.state.facet[contact_status(pair) .!= OPEN])) > 1
end

@testset "shell surface" begin
    nodes = [Node((0.0, 0.0, 0.0)), Node((2.0, 0.0, 0.0)), Node((2.0, 2.0, 0.0)), Node((0.0, 2.0, 0.0)),
        Node((0.8, 0.8, -0.01)), Node((1.2, 0.8, -0.01)), Node((1.2, 1.2, -0.01)), Node((0.8, 1.2, -0.01))]
    grid = Grid([Quadrilateral((1, 2, 3, 4)), Quadrilateral((5, 6, 7, 8))], nodes)
    dh = make_dh(grid)
    u = zeros(ndofs(dh))
    # the shell normal is +z; the small plate has pushed 0.01 through it from above
    pair = ContactPair(dh, [5, 6, 7, 8], shell_surface(grid, [1]); kn = 1000.0, margin = 0.5)
    r = contact_residual!(zeros(ndofs(dh)), pair, u)
    @test contact_resultant(pair) ≈ Vec(0.0, 0.0, 4 * 1000.0 * 0.01)
    nd = nodal_dofs(dh)
    @test sum(r[nd[3, 1:4]]) ≈ 40.0 && sum(r[nd[3, 5:8]]) ≈ -40.0
    @test abs(sum(r[nd[1, :]])) + abs(sum(r[nd[2, :]])) < 1.0e-12
    # contact thickness: with offset 0.05 the plate (0.01 behind the mid-surface) is 0.06 in
    pair = ContactPair(dh, [5, 6, 7, 8], shell_surface(grid, [1]); kn = 1000.0, margin = 0.5, offset = 0.05)
    contact_residual!(zeros(ndofs(dh)), pair, u)
    @test all(contact_gaps(pair) .≈ -0.06)
    @test contact_resultant(pair) ≈ Vec(0.0, 0.0, 4 * 1000.0 * 0.06)
    r0 = zeros(ndofs(dh)); Kc = contact_residual_and_tangent!(r0, pair, u)
    @test tangent_error(pair, u .+ 1.0e-4 .* sin.(1:ndofs(dh)); h = 1.0e-7) < 1.0e-6
    # the plate 0.03 in front of the mid-surface still touches (gap -0.02)
    up = copy(u); up[nd[3, 5:8]] .= 0.04
    contact_residual!(zeros(ndofs(dh)), pair, up)
    @test all(contact_gaps(pair) .≈ -0.02)
    # smoothed penalty: quadratic below the smoothing length, linear (shifted) above, consistent tangent
    for (sm, fexp) in ((0.1, 1000.0 * 0.06^2 / 0.2), (0.02, 1000.0 * (0.06 - 0.01)))
        ps = ContactPair(dh, [5, 6, 7, 8], shell_surface(grid, [1]); kn = 1000.0, margin = 0.5, offset = 0.05, smoothing = sm)
        contact_residual!(zeros(ndofs(dh)), ps, u)
        @test contact_resultant(ps) ≈ Vec(0.0, 0.0, 4 * fexp)
        @test tangent_error(ps, u .+ 1.0e-4 .* sin.(1:ndofs(dh)); h = 1.0e-7) < 1.0e-6
    end
    # contact side flipped: the plate is now on the open side
    pair = ContactPair(dh, [5, 6, 7, 8], shell_surface(grid, [1]; flip = true); kn = 1000.0, margin = 0.5)
    contact_residual!(zeros(ndofs(dh)), pair, u)
    @test all(==(OPEN), contact_status(pair))
    @test all(contact_gaps(pair) .≈ 0.01)
end
