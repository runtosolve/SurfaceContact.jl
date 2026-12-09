using Test
using SurfaceContact
using Ferrite, LinearAlgebra, SparseArrays

include("fe_utils.jl")

@testset "SurfaceContact.jl" begin
    include("test_geometry.jl")
    include("test_friction_law.jl")
    include("test_static_2d.jl")
    include("test_explicit.jl")
    include("test_3d.jl")
end
