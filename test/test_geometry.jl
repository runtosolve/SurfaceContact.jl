using SurfaceContact: closest_point, interpolate, facet_normal, project, facet_area
import ForwardDiff
using Random

@testset "closest-point projection" begin
    # segment
    seg = (Vec(0.0, 0.0), Vec(2.0, 0.0))
    @test closest_point(Vec(0.5, 1.0), seg)[1] ≈ -0.5
    @test closest_point(Vec(-3.0, 1.0), seg)[1] == -1.0
    @test closest_point(Vec(5.0, -1.0), seg)[1] == 1.0
    @test facet_normal(seg, Vec{1}((0.0,))) ≈ Vec(0.0, -1.0)      # CCW cell lies above

    # triangle and quad against a brute-force search
    rng = MersenneTwister(1)
    tri = (Vec(0.0, 0.0, 0.0), Vec(1.0, 0.1, 0.2), Vec(0.2, 1.1, -0.1))
    quad = (Vec(0.0, 0.0, 0.0), Vec(1.0, 0.1, 0.2), Vec(1.2, 1.1, 0.5), Vec(-0.1, 0.9, -0.3))  # warped
    grid1 = range(0, 1; length = 201)
    for _ in 1:200
        p = Vec{3}(Tuple(2 .* rand(rng, 3) .- 0.5))
        ξ = closest_point(p, tri)
        @test ξ[1] >= 0 && ξ[2] >= 0 && ξ[1] + ξ[2] <= 1 + 1.0e-14
        dmin = minimum(norm(p - interpolate(tri, Vec(a, b * (1 - a)))) for a in grid1, b in grid1)
        @test norm(p - interpolate(tri, ξ)) <= dmin + 1.0e-12
        @test norm(p - interpolate(tri, ξ)) >= dmin - 2.0e-2

        ξ = closest_point(p, quad)
        @test all(abs.(ξ) .<= 1)
        dmin = minimum(norm(p - interpolate(quad, Vec(2a - 1, 2b - 1))) for a in grid1, b in grid1)
        @test norm(p - interpolate(quad, ξ)) <= dmin + 1.0e-10
        @test norm(p - interpolate(quad, ξ)) >= dmin - 2.0e-2
    end
    @test facet_area(quad) > 0 && facet_area(tri) > 0

    # derivative of the projection (through the Newton iteration) against finite differences
    for facet in (tri, quad), p0 in (Vec(0.4, 0.3, 0.6), Vec(1.6, 0.4, 0.3))
        f(v) = begin
            p = Vec{3}(Tuple(v[1:3]))
            x = ntuple(a -> Vec{3}(Tuple(v[3a .+ (1:3)])), length(facet))
            pr = project(p, x, map(_ -> false, facet), 0.01)
            [pr.g, pr.n..., pr.xc...]
        end
        v0 = vcat(collect(p0), (collect(x) for x in facet)...)
        J = ForwardDiff.jacobian(f, v0)
        h = 1.0e-6
        Jfd = hcat(((f(v0 + h * e) - f(v0 - h * e)) / 2h for e in eachcol(Matrix(1.0I, length(v0), length(v0))))...)
        @test J ≈ Jfd atol = 1.0e-6
    end
end

@testset "free and shared edges" begin
    seg = (Vec(0.0, 0.0), Vec(1.0, 0.0))                # normal (0, -1): body is above
    # penetrating point under the interior of the segment
    p = project(Vec(0.5, 0.1), seg, (true, true), 0.01)
    @test p.code == 1 && p.g ≈ -0.1 && p.n ≈ Vec(0.0, -1.0)
    # open point
    p = project(Vec(0.5, -0.1), seg, (true, true), 0.01)
    @test p.code == 0 && p.g ≈ 0.1
    # behind the segment but past a free end: rejected
    @test project(Vec(1.2, 0.1), seg, (true, true), 0.01).code == -1
    # same point, shared (concave) end: distance to the end node
    p = project(Vec(1.2, 0.1), seg, (true, false), 0.01)
    @test p.code == 1 && p.g ≈ -hypot(0.2, 0.1)
    # within the edge extension of a free end: still in contact
    @test project(Vec(1.005, 0.1), seg, (true, true), 0.01).code == 1
end
