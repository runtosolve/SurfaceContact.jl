"""
    SurfaceContact

Penalty-based surface-to-surface contact with Coulomb friction for finite element
models built with Ferrite.jl.

The formulation follows two references:

* Hallquist, J.O., Goudreau, G.L., and Benson, D.J. (1985). "Sliding interfaces with
  contact-impact in large-scale Lagrangian computations." *Computer Methods in Applied
  Mechanics and Engineering*, 51, 107-137. (slave node / master segment penalty
  treatment, symmetric two-pass option, interface stiffness from the bulk modulus,
  bucket search, friction force limited by radial return; the basis of LS-DYNA contact)
* Wriggers, P. (2006). *Computational Contact Mechanics*, 2nd ed., Springer.
  (node-to-segment discretization, closest-point projection, penalty regularization of
  the normal and tangential constraints, elastic-plastic analogy and return mapping for
  Coulomb friction, consistent linearization for implicit solution)
"""
module SurfaceContact

using Ferrite
using ForwardDiff
using LinearAlgebra
using SparseArrays
using StaticArrays

export ContactSurface, shell_surface, RigidPlane, RigidSphere, move!
export ContactPair, symmetric_pairs, penalty_stiffness, nodal_dofs, tributary_areas
export contact_residual!, contact_residual_and_tangent!, update_contact!, reset_contact!
export contact_resultant, contact_status, contact_gaps, contact_normal_forces,
    contact_friction_forces, slave_nodes
export OPEN, STICK, SLIP

include("geometry.jl")
include("surfaces.jl")
include("kernels.jl")
include("pair.jl")
include("search.jl")
include("assembly.jl")

end
