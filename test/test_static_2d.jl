# Implicit (Newton) verification problems in 2D plane strain.

"Lower block [x0,x1]x[0,1] and upper block [0,1]x[1,1+h] in one grid."
function two_blocks_2d(nlower, nupper; lower_x = (0.0, 1.0), h = 1.0)
    g1 = generate_grid(Quadrilateral, nlower, Vec(lower_x[1], 0.0), Vec(lower_x[2], 1.0))
    g2 = generate_grid(Quadrilateral, nupper, Vec(0.0, 1.0), Vec(1.0, 1.0 + h))
    return merge_grids(g1, g2)
end

"Consistent nodal forces for a uniform traction `t` on a facet set (2D, linear facets)."
function traction_load(dh, name, t)
    f = zeros(ndofs(dh))
    nd = nodal_dofs(dh)
    grid = dh.grid
    for facet in ContactSurface(grid, name).facets
        L = norm(get_node_coordinate(grid, facet[2]) - get_node_coordinate(grid, facet[1]))
        for n in facet, d in 1:2
            f[nd[d, n]] += t[d] * L / 2
        end
    end
    return f
end

@testset "contact patch test (2D)" begin
    E, ν, p, εN = 1000.0, 0.3, 5.0, 1.0e5
    for passes in (1, 2), nupper in ((4, 4), (8, 3))
        grid = two_blocks_2d((4, 4), nupper)
        dh = make_dh(grid)
        K = elastic_stiffness(dh, E, ν)
        lower, upper = ContactSurface(grid, "lower_top"), ContactSurface(grid, "upper_bottom")
        pairs = passes == 1 ? (ContactPair(dh, upper, lower; kn = εN, area_weighted = true),) :
            symmetric_pairs(dh, upper, lower; kn = εN, area_weighted = true)
        ch = ConstraintHandler(dh)
        add!(ch, Dirichlet(:u, getfacetset(grid, "lower_bottom"), (x, t) -> 0.0, 2))
        add!(ch, Dirichlet(:u, union(getfacetset(grid, "lower_left"), getfacetset(grid, "upper_left")), (x, t) -> 0.0, 1))
        close!(ch); update!(ch, 0.0)
        fext = traction_load(dh, "upper_top", (0.0, -p))
        u = zeros(ndofs(dh))
        hist = newton!(u, K, fext, ch, pairs)
        @test length(hist) <= 4
        # exact solution: uniform uniaxial stress σyy = -p in both blocks
        εyy = -p * (1 - ν^2) / E
        εxx = p * ν * (1 + ν) / E
        nd = nodal_dofs(dh)
        gaps = vcat((contact_gaps(c) for c in pairs)...)
        if nupper == (4, 4)
            # matching meshes transmit the uniform pressure exactly
            pen = p / (passes * εN)
            @test all(g -> isapprox(g, -pen; rtol = 1.0e-8), gaps)
            for n in 1:getnnodes(grid)
                X = get_node_coordinate(grid, n)
                isupper = n > getnnodes(grid) ÷ 2
                uy = isupper ? εyy * X[2] - pen : εyy * X[2]
                @test u[nd[1, n]] ≈ εxx * X[1] atol = 1.0e-10
                @test u[nd[2, n]] ≈ uy atol = 1.0e-10
            end
        else
            # non-matching meshes: node-to-segment contact does not pass the patch test
            # exactly; the error in the transmitted pressure must stay small
            top = facet_nodes(grid, "upper_top")
            uy = [u[nd[2, n]] for n in top]
            exact = εyy * 2.0 - p / (passes * εN)
            @test maximum(abs.(uy .- exact)) / abs(exact) < 0.02
        end
        # total force through the interface equals the applied load (the second pass
        # reports the force on the lower surface, which is downward)
        @test sum(i -> (-1)^(i + 1) * contact_resultant(pairs[i])[2], 1:passes) ≈ p rtol = 1.0e-8
    end
end

@testset "elastic block sliding on a rigid plane (2D)" begin
    E, ν, μ = 1000.0, 0.3, 0.3
    grid = generate_grid(Quadrilateral, (8, 4), Vec(0.0, 0.0), Vec(1.0, 0.5))
    dh = make_dh(grid)
    K = elastic_stiffness(dh, E, ν)
    pair = ContactPair(dh, ContactSurface(grid, "bottom"), RigidPlane((0.0, 0.0), (0.0, 1.0)); kn = 1.0e6, kt = 1.0e5, μ, area_weighted = true)
    top = getfacetset(grid, "top")
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, top, (x, t) -> t <= 1 ? -0.002t : -0.002, 2))
    add!(ch, Dirichlet(:u, top, (x, t) -> t <= 1 ? 0.0 : 0.004 * (t <= 2 ? t - 1 : 3 - t), 1))
    close!(ch)
    u = zeros(ndofs(dh)); fext = zeros(ndofs(dh))
    ratio = Float64[]; nslip = Int[]; iters = Int[]
    for t in vcat(1.0, 1.1:0.1:2.0, 2.02)
        update!(ch, t)
        hist = newton!(u, K, fext, ch, pair)
        push!(iters, length(hist))
        # quadratic convergence of the consistent tangent: the last step is a big drop
        length(hist) >= 3 && @test hist[end] < 1.0e-3 * hist[end - 1] || hist[end] < 1.0e-8
        fn = contact_normal_forces(pair); ft = contact_friction_forces(pair)
        @test all(i -> norm(ft[i]) <= μ * fn[i] * (1 + 1.0e-10), eachindex(fn))      # Coulomb cone
        R = contact_resultant(pair)
        push!(ratio, -R[1] / R[2]); push!(nslip, count(==(SLIP), contact_status(pair)))
        # equilibrium: contact resultant balances the reactions at the top
        react = K * u
        nd = nodal_dofs(dh)
        topn = facet_nodes(grid, "top")
        @test sum(react[nd[1, topn]]) ≈ -R[1] atol = 1.0e-7
        @test sum(react[nd[2, topn]]) ≈ -R[2] atol = 1.0e-7
    end
    @test maximum(iters) <= 10
    @test abs(ratio[1]) < 0.3 && nslip[1] < 9           # pressing only: Poisson spreading, below gross slip
    @test issorted(ratio[1:8])                           # friction builds up monotonically
    @test ratio[end - 1] ≈ μ rtol = 1.0e-10              # gross sliding: T = μ N exactly
    @test nslip[end - 1] == 9
    @test nslip[end] == 0 && ratio[end] < μ              # reversal: everything sticks again
end

@testset "Hertz contact: rigid cylinder on an elastic block" begin
    E, ν, R = 1000.0, 0.3, 1.0
    grid = generate_grid(Quadrilateral, (120, 40), Vec(-1.0, -1.0), Vec(1.0, 0.0))
    transform_coordinates!(grid, x -> Vec(sign(x[1]) * abs(x[1])^1.6, -abs(x[2])^1.8))   # refine at the contact
    dh = make_dh(grid)
    K = elastic_stiffness(dh, E, ν)
    surface = ContactSurface(grid, "top")
    cyl = RigidSphere((0.0, R), R)
    pair = ContactPair(dh, surface, cyl; kn = 1.0e7, area_weighted = true)
    ch = ConstraintHandler(dh)
    add!(ch, Dirichlet(:u, getfacetset(grid, "bottom"), (x, t) -> zero(Vec{2}), [1, 2]))
    close!(ch); update!(ch, 0.0)
    u = zeros(ndofs(dh)); fext = zeros(ndofs(dh))
    area = tributary_areas(surface, grid)
    Estar = E / (1 - ν^2)
    for δ in (0.004, 0.008, 0.012)
        move!(cyl, (0.0, R - δ))
        hist = newton!(u, K, fext, ch, pair)
        @test length(hist) <= 12
        P = -contact_resultant(pair)[2]
        a = sqrt(4 * P * R / (π * Estar))             # Hertz half-width
        p0 = 2 * P / (π * a)                          # Hertz peak pressure
        fn = contact_normal_forces(pair)
        active = findall(!=(OPEN), contact_status(pair))
        x = [get_node_coordinate(grid, slave_nodes(pair)[i])[1] for i in active]
        pnum = [fn[i] / area[slave_nodes(pair)[i]] for i in active]
        anum = sum(area[slave_nodes(pair)[i]] for i in active) / 2
        hmax = maximum(area[slave_nodes(pair)[i]] for i in active)
        @test length(active) >= 15
        @test anum ≈ a atol = hmax                    # half-width within one node spacing
        @test maximum(pnum) ≈ p0 rtol = 0.03
        ph = [p0 * sqrt(max(0, 1 - (xi / a)^2)) for xi in x]
        @test sqrt(sum(abs2, pnum - ph) / sum(abs2, ph)) < 0.06     # pressure distribution
        @test abs(sum(i -> fn[i] * x[findfirst(==(i), active)], active)) < 1.0e-6 * P   # symmetric
    end
end

@testset "deformable-deformable sliding with friction (2D)" begin
    E, ν, μ = 1000.0, 0.3, 0.25
    for passes in (1, 2)
        grid = two_blocks_2d((9, 3), (4, 2); lower_x = (-1.0, 2.0), h = 0.5)
        dh = make_dh(grid)
        K = elastic_stiffness(dh, E, ν)
        lower, upper = ContactSurface(grid, "lower_top"), ContactSurface(grid, "upper_bottom")
        kw = (kn = 2.0e5, kt = 2.0e5, μ = μ, area_weighted = true)
        pairs = passes == 1 ? (ContactPair(dh, upper, lower; kw...),) : symmetric_pairs(dh, upper, lower; kw...)
        ch = ConstraintHandler(dh)
        add!(ch, Dirichlet(:u, getfacetset(grid, "lower_bottom"), (x, t) -> zero(Vec{2}), [1, 2]))
        add!(ch, Dirichlet(:u, getfacetset(grid, "upper_top"), (x, t) -> Vec(t <= 1 ? 0.0 : 0.05 * (t - 1), -0.002 * min(t, 1.0)), [1, 2]))
        close!(ch)
        u = zeros(ndofs(dh)); fext = zeros(ndofs(dh))
        nd = nodal_dofs(dh)
        base = facet_nodes(grid, "lower_bottom")
        maxit = 0
        for t in 1.0:1.0:13.0            # slides 0.6, across two lower facets (size 1/3)
            update!(ch, t)
            hist = newton!(u, K, fext, ch, pairs)
            maxit = max(maxit, length(hist))
            react = K * u
            Rx, Ry = sum(react[nd[1, base]]), sum(react[nd[2, base]])     # support reactions
            Rc = sum(contact_resultant(pairs[1]))
            if t >= 2
                # gross sliding: every node in contact is exactly on the Coulomb cone, and
                # the support reactions give T = μ N (up to the small tilt of the deformed
                # master facets, whose normals define "normal" and "tangential")
                @test Rx / Ry ≈ -μ rtol = 2.0e-3
                @test all(c -> all(!=(STICK), contact_status(c)), pairs)
                for c in pairs, i in findall(==(SLIP), contact_status(c))
                    @test norm(contact_friction_forces(c)[i]) ≈ μ * contact_normal_forces(c)[i] rtol = 1.0e-12
                end
            end
            for c in pairs
                fn = contact_normal_forces(c); ft = contact_friction_forces(c)
                @test all(i -> norm(ft[i]) <= μ * fn[i] * (1 + 1.0e-10), eachindex(fn))
            end
            # global equilibrium of the lower block
            Rtot = sum(c -> (c === pairs[1] ? -1 : 1) * contact_resultant(c), pairs)
            @test Rtot[1] ≈ -Rx atol = 1.0e-7
            @test Rtot[2] ≈ -Ry atol = 1.0e-7
        end
        @test maxit <= 20
    end
end
