# Coulomb stick-slip law for a single node against the analytical elastic-plastic
# (spring-slider) solution, objectivity, momentum balance, and the consistent tangent.

"Reference spring-slider: returns the friction force history for a slip path `s`."
function spring_slider(spath, kt, limit)
    q = spath[1]                       # stick point
    f = Float64[]
    for s in spath
        trial = -kt * (s - q)
        if abs(trial) > limit
            trial = sign(trial) * limit
            q = s + trial / kt
        end
        push!(f, trial)
    end
    return f
end

rigid_motion(dh, c) = (u = zeros(ndofs(dh)); nd = nodal_dofs(dh); for n in axes(nd, 2), d in axes(nd, 1); u[nd[d, n]] = c[d]; end; u)

@testset "stick-slip cycle on a rigid plane" begin
    grid = generate_grid(Quadrilateral, (1, 1), Vec(0.0, 0.0), Vec(1.0, 1.0))
    dh = make_dh(grid)
    kn, kt, μ, δ = 2000.0, 500.0, 0.3, 0.01
    pair = ContactPair(dh, ContactSurface(grid, "bottom"), RigidPlane((0.0, 0.0), (0.0, 1.0)); kn, kt, μ)
    limit = μ * kn * δ
    sy = limit / kt
    spath = vcat(range(0, 3sy; length = 31), range(3sy, -2sy; length = 51), range(-2sy, -0.5sy; length = 16))
    ref = spring_slider(spath, kt, limit)
    for (s, fref) in zip(spath, ref)
        u = rigid_motion(dh, (s, -δ))
        r = contact_residual!(zeros(ndofs(dh)), pair, u)
        update_contact!(pair)
        @test all(contact_normal_forces(pair) .≈ kn * δ)
        @test all(f -> isapprox(f[1], fref; atol = 1.0e-10) && abs(f[2]) < 1.0e-12, contact_friction_forces(pair))
        R = contact_resultant(pair)
        @test R ≈ Vec(2fref, 2kn * δ)
        @test sum(r) ≈ -(R[1] + R[2])           # residual holds minus the nodal forces
    end
    @test count(==(SLIP), contact_status(pair)) == 0   # ended on an elastic (stick) branch
    # separation clears the history: after moving while open, closing straight down
    # gives no friction
    update_contact!(pair, rigid_motion(dh, (0.0, 0.1)))
    @test all(==(OPEN), contact_status(pair))
    update_contact!(pair, rigid_motion(dh, (5.0, 0.1)))
    update_contact!(pair, rigid_motion(dh, (5.0, -δ)))
    @test all(f -> norm(f) < 1.0e-12, contact_friction_forces(pair))
    @test all(contact_normal_forces(pair) .≈ kn * δ)
    # a node that closes while moving tangentially picks up friction in the same step
    update_contact!(pair, rigid_motion(dh, (5.0, 0.1)))
    update_contact!(pair, rigid_motion(dh, (5.0 + 0.5sy, -δ)))
    @test all(f -> f[1] ≈ -0.5limit, contact_friction_forces(pair))

    # a tangentially moving wall drags the body through friction
    pair = ContactPair(dh, ContactSurface(grid, "bottom"), RigidPlane((0.0, 0.0), (0.0, 1.0)); kn, kt, μ)
    u = rigid_motion(dh, (0.0, -δ))
    update_contact!(pair, u)
    move!(pair.master, (0.5sy, 0.0))
    contact_residual!(zeros(ndofs(dh)), pair, u)
    @test all(f -> f[1] ≈ kt * 0.5sy, contact_friction_forces(pair))
    move!(pair.master, (10sy, 0.0))
    contact_residual!(zeros(ndofs(dh)), pair, u)
    @test all(f -> f[1] ≈ limit, contact_friction_forces(pair))
    @test all(==(SLIP), contact_status(pair))
end

"Three base quads [0,3]x[-1,0] and one slider quad resting on them."
function slider_grid()
    nodes = [Node((x, y)) for y in (-1.0, 0.0) for x in 0.0:1.0:3.0]        # 1-8
    append!(nodes, [Node((1.2, 0.0)), Node((1.7, 0.0)), Node((1.7, 0.5)), Node((1.2, 0.5))])
    cells = [Quadrilateral((i, i + 1, i + 5, i + 4)) for i in 1:3]
    push!(cells, Quadrilateral((9, 10, 11, 12)))
    fs = Dict("base_top" => Set(FacetIndex(c, 3) for c in 1:3), "slider_bottom" => Set([FacetIndex(4, 1)]))
    return Grid(cells, nodes; facetsets = fs)
end

@testset "sliding over deformable facets" begin
    grid = slider_grid()
    dh = make_dh(grid)
    nd = nodal_dofs(dh)
    kn, kt, μ, δ = 2000.0, 500.0, 0.3, 0.01
    pair = ContactPair(dh, ContactSurface(grid, "slider_bottom"), ContactSurface(grid, "base_top"); kn, kt, μ)
    limit = μ * kn * δ
    spath = vcat(range(0, 1.2; length = 61), range(1.2, 0.9; length = 16))   # crosses the facet joint at x = 2
    ref = spring_slider(spath, kt, limit)
    slider(s) = (u = zeros(ndofs(dh)); for n in 9:12; u[nd[1, n]] = s; u[nd[2, n]] = -δ; end; u)
    for (s, fref) in zip(spath, ref)
        u = slider(s)
        r = contact_residual!(zeros(ndofs(dh)), pair, u)
        update_contact!(pair)
        @test all(f -> isapprox(f[1], fref; atol = 1.0e-9), contact_friction_forces(pair))
        @test all(contact_normal_forces(pair) .≈ kn * δ)
        # linear momentum: forces on the base balance those on the slider
        @test abs(sum(r[nd[1, :]])) < 1.0e-10 && abs(sum(r[nd[2, :]])) < 1.0e-10
        @test sum(r[nd[1, 9:12]]) ≈ -2fref atol = 1.0e-9
    end
    @test pair.state.facet == [3, 3]        # both nodes started on facet 2 and crossed the joint

    # objectivity: rotate and translate everything rigidly; the forces rotate with it
    u = slider(0.9)
    r = contact_residual!(zeros(ndofs(dh)), pair, u)
    θ = 0.7; Rm = [cos(θ) -sin(θ); sin(θ) cos(θ)]; c = [0.3, -0.2]
    urot = zeros(ndofs(dh))
    for n in 1:getnnodes(grid)
        X = collect(get_node_coordinate(grid, n))
        urot[nd[:, n]] = Rm * (X + u[nd[:, n]]) + c - X
    end
    pair.margin = 1.0       # the rotated bounding boxes are larger; keep the search generous
    rrot = contact_residual!(zeros(ndofs(dh)), pair, urot)
    @test norm(r) > 1
    for n in 1:getnnodes(grid)
        @test rrot[nd[:, n]] ≈ Rm * r[nd[:, n]] atol = 1.0e-9
    end

    # consistent tangent in stick and in slip (finite differences)
    update_contact!(pair, slider(0.9))
    us = slider(0.9 + 0.3 * limit / kt); us[nd[2, 6]] += 0.002; us[nd[1, 7]] -= 0.001
    contact_residual!(zeros(ndofs(dh)), pair, us)
    @test all(==(STICK), contact_status(pair))
    @test tangent_error(pair, us) < 1.0e-6
    us = slider(0.9 + 3 * limit / kt); us[nd[2, 6]] += 0.002; us[nd[1, 7]] -= 0.001
    contact_residual!(zeros(ndofs(dh)), pair, us)
    @test all(==(SLIP), contact_status(pair))
    @test tangent_error(pair, us) < 1.0e-6
end
