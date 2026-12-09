# Explicit (central difference) verification problems, in the manner of Hallquist et al.
# (1985): contact-impact against a rigid wall, and sliding with friction.

"Central-difference integration. `callback(step, t, u, v)` is called after every step."
function explicit!(u, v, K, m, fext, pairs, dt, nsteps; callback = (args...) -> nothing)
    f = zeros(length(u))
    for step in 1:nsteps
        mul!(f, K, u)
        contact_residual!(f, pairs, u)
        update_contact!(pairs)
        @. v += dt * (fext - f) / m          # v is staggered at half steps
        @. u += dt * v
        callback(step, step * dt, u, v)
    end
    return u, v
end

@testset "elastic bar impact on a rigid wall (explicit)" begin
    E, ν, ρ, L, h, v0, gap0 = 1000.0, 0.0, 1.0, 1.0, 0.01, 1.0, 0.002
    grid = generate_grid(Quadrilateral, (100, 1), Vec(gap0, 0.0), Vec(gap0 + L, h))
    dh = make_dh(grid)
    K = elastic_stiffness(dh, E, ν)
    m = lumped_mass(dh, ρ)
    nd = nodal_dofs(dh)
    face = ContactSurface(grid, "left")
    # interface stiffness from the bulk modulus of the impacting element (Hallquist 1985)
    kn = penalty_stiffness(grid, face, E / (3 * (1 - 2ν)); scale = 1.0)
    @test kn ≈ [E / 3]
    pair = ContactPair(dh, face, RigidPlane((0.0, 0.0), (1.0, 0.0)); kn = kn[1])
    c = sqrt(E / ρ)
    dt = 0.5 * (L / 100) / c
    u = zeros(ndofs(dh)); v = zeros(ndofs(dh)); v[nd[1, :]] .= -v0
    mass = sum(m[nd[1, :]])
    energy(u, v) = 0.5 * dot(u, K * u) + 0.5 * sum(m .* v .^ 2)
    E0 = energy(u, v)
    tcontact = Float64[]; impulse = Ref(0.0); peak = Ref(0.0)
    cb = (step, t, u, v) -> begin
        F = contact_resultant(pair)[1]
        F > 0 && push!(tcontact, t)
        impulse[] += F * dt
        peak[] = max(peak[], F)
    end
    explicit!(u, v, K, m, zeros(ndofs(dh)), pair, dt, round(Int, 0.12 / dt); callback = cb)
    duration = tcontact[end] - tcontact[1]
    vmean = sum(m[nd[1, :]] .* v[nd[1, :]]) / mass
    @test all(==(OPEN), contact_status(pair))                 # the bar has left the wall
    @test duration ≈ 2L / c rtol = 0.03                       # wave travels down the bar and back
    @test impulse[] ≈ mass * (vmean + v0) rtol = 1.0e-8       # impulse = change of momentum
    @test vmean ≈ v0 rtol = 0.02                              # elastic rebound at the impact speed
    @test peak[] ≈ ρ * c * v0 * h rtol = 0.2                  # plateau force ρ c v A (plus ringing)
    @test impulse[] / duration ≈ ρ * c * v0 * h rtol = 0.03   # mean force during contact
    # the penalty spring is elastic, so energy is conserved once the bar is free again
    @test energy(u, v) ≈ E0 rtol = 2.0e-3
end

@testset "block sliding to rest under Coulomb friction (explicit)" begin
    E, ν, ρ, g, μ, v0 = 1.0e4, 0.3, 1.0, 10.0, 0.3, 1.0
    W, H = 0.4, 0.05          # a flat block, so the friction couple causes little rocking
    grid = generate_grid(Quadrilateral, (8, 1), Vec(0.0, 0.0), Vec(W, H))
    dh = make_dh(grid)
    K = elastic_stiffness(dh, E, ν)
    m = lumped_mass(dh, ρ)
    nd = nodal_dofs(dh)
    pair = ContactPair(dh, ContactSurface(grid, "bottom"), RigidPlane((0.0, 0.0), (0.0, 1.0)); kn = 1.0e5, kt = 1.0e5, μ, area_weighted = true)
    fext = zeros(ndofs(dh)); fext[nd[2, :]] .= -g .* m[nd[2, :]]
    weight = ρ * W * H * g
    # start from static equilibrium under gravity
    ch = ConstraintHandler(dh); close!(ch)
    u = zeros(ndofs(dh))
    newton!(u, K, fext, ch, pair)
    @test contact_resultant(pair)[2] ≈ weight rtol = 1.0e-8
    v = zeros(ndofs(dh)); v[nd[1, :]] .= v0
    mass = sum(m[nd[1, :]])
    xmean(w) = sum(m[nd[1, :]] .* w[nd[1, :]]) / mass
    x0 = xmean(u)
    dt = 1.0e-4
    tstop = v0 / (μ * g)
    samples = Dict{Float64, NTuple{3, Float64}}()
    conedev = Ref(0.0); slidedev = Ref(0.0); nslide = Ref(0); impulse = Ref(0.0)
    cb = (step, t, u, v) -> begin
        R = contact_resultant(pair)
        impulse[] += R[1] * dt
        # no node ever leaves the Coulomb cone
        fn = contact_normal_forces(pair); ft = contact_friction_forces(pair)
        conedev[] = max(conedev[], maximum(i -> norm(ft[i]) - μ * fn[i], eachindex(fn)))
        # while every node in contact slides forward, the friction force is exactly μ N
        if R[2] > 0 && all(i -> fn[i] == 0 || ft[i][1] < 0 && contact_status(pair)[i] == SLIP, eachindex(fn))
            slidedev[] = max(slidedev[], abs(-R[1] / R[2] - μ)); nslide[] += 1
        end
        for ts in (0.1, 0.2, 0.3, 0.6)
            abs(t - ts) < dt / 2 && (samples[ts] = (xmean(u) - x0, xmean(v), R[2] > 0 ? -R[1] / R[2] : 0.0))
        end
    end
    explicit!(u, v, K, m, fext, pair, dt, round(Int, 0.6 / dt); callback = cb)
    for ts in (0.1, 0.2, 0.3)                                 # uniform deceleration μ g
        x, vel, ratio = samples[ts]
        @test vel ≈ v0 - μ * g * ts atol = 0.005 * v0
        @test x ≈ v0 * ts - μ * g * ts^2 / 2 rtol = 0.01
    end
    @test conedev[] < 1.0e-10
    @test slidedev[] < 1.0e-10
    @test nslide[] * dt > 0.8 * tstop                         # true for most of the slide
    x, vel, ratio = samples[0.6]                              # at rest, held by stick friction
    @test tstop < 0.6
    @test x ≈ v0^2 / (2 * μ * g) rtol = 0.01                  # stopping distance
    @test abs(vel) < 0.01 * v0
    @test impulse[] ≈ mass * (vel - v0) rtol = 1.0e-8           # friction impulse = momentum lost
    @test abs(ratio) < μ
    @test count(==(STICK), contact_status(pair)) >= 3
end
