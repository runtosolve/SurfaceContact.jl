# SurfaceContact.jl

Penalty contact between surfaces, with Coulomb friction, for finite element models built
with [Ferrite.jl](https://github.com/Ferrite-FEM/Ferrite.jl). It works for implicit
(Newton) and explicit (central difference) analyses, in 2D and 3D.

## Theory

The formulation follows the two contact references behind LS-DYNA and Abaqus-style
general contact:

- Hallquist, J.O., Goudreau, G.L., and Benson, D.J. (1985). "Sliding interfaces with
  contact-impact in large-scale Lagrangian computations." *Computer Methods in Applied
  Mechanics and Engineering*, 51, 107–137.
- Wriggers, P. (2006). *Computational Contact Mechanics*, 2nd ed., Springer.

| Ingredient | What the package does | Source |
|---|---|---|
| Discretization | Slave nodes against master segments (node-to-segment). Optional symmetric two-pass treatment. | Hallquist et al.; Wriggers |
| Normal contact | Penalty: `f_N = kn · ⟨−g⟩` along the master normal, `g` from the closest-point projection. | Hallquist et al.; Wriggers |
| Interface stiffness | Nodal spring `k = f · K · A² / V` from the bulk modulus (`penalty_stiffness`), or a penalty per unit area times the slave tributary area (`area_weighted = true`). | Hallquist et al.; Wriggers |
| Friction | Coulomb, regularized by a tangential spring `kt`. Trial force from the slip since the last step, returned to the cone `‖f_T‖ ≤ μ f_N` (stick/slip). | Hallquist et al.; Wriggers |
| Search | Bucket sort of master facets (global), closest-point projection (local). | Hallquist et al.; Wriggers |
| Implicit tangent | Consistent linearization of the whole algorithm, by automatic differentiation. Unsymmetric in slip. | Wriggers |

The friction "stick point" of each slave node is stored on the master surface (facet and
parametric coordinates), so friction forces are objective under rigid motion and nodes
can slide from facet to facet.

## Quick start

```julia
using Ferrite, SurfaceContact

# grid with both bodies, dh with a vector displacement field :u
slave  = ContactSurface(grid, "upper_bottom")     # from a Ferrite facet set
master = ContactSurface(grid, "lower_top")
pair = ContactPair(dh, slave, master; kn = 2e5, kt = 2e5, μ = 0.25, area_weighted = true)

# implicit: inside a Newton iteration
r  = K * u - fext                                  # residual = f_int − f_ext
Kc = contact_residual_and_tangent!(r, pair, u)     # adds contact to r, returns sparse tangent
A  = K + Kc
# ... apply constraints, solve, and when the step has converged:
update_contact!(pair)                              # commit the friction history

# explicit: every time step
mul!(f, K, u)                                      # internal force
contact_residual!(f, pair, u)
update_contact!(pair)
@. v += dt * (fext - f) / m
@. u += dt * v
```

Master surfaces:

- `ContactSurface(grid, facetset)`: deformable; 2-node lines (2D), 3-node triangles and
  4-node quadrilaterals (3D).
- `shell_surface(grid, cellset; flip)`: shell cells used as the surface (one side).
- `RigidPlane(point, normal)` and `RigidSphere(center, radius)` (a cylinder in 2D): rigid
  walls and indenters. Move them with `move!`.

Other functions: `symmetric_pairs` (two-pass), `penalty_stiffness`, `tributary_areas`,
and the results of the last evaluation for each slave node: `contact_status`
(`OPEN`/`STICK`/`SLIP`), `contact_gaps`, `contact_normal_forces`,
`contact_friction_forces`, `contact_resultant`.

A complete example is in `examples/sliding_blocks.jl`.

## Verification

`test/` holds the verification problems (run with `] test SurfaceContact`).

| Problem | Checked against | Result |
|---|---|---|
| Single node, load–unload–reload slip path, rigid and deformable masters | Analytical spring–slider (elastic–plastic) solution | exact (1e-10) |
| Rigid rotation of a sliding assembly | Objectivity: forces rotate with the bodies | exact |
| Consistent tangent in stick, slip, open (2D, 3D quads and triangles) | Central finite differences | < 1e-5 |
| Contact patch test, matching meshes, one and two pass (2D quad, 3D hex) | Uniform stress, linear displacement field | exact (1e-10) |
| Contact patch test, non-matching meshes (2D) | Uniform stress | within 2% (known node-to-segment limitation) |
| Hertz: rigid cylinder on elastic block, frictionless | Peak pressure, half-width, pressure distribution | peak within 0.5%, distribution within 1.5% |
| Elastic block pressed and dragged on a rigid plane, with reversal (2D); oblique drag (3D) | Coulomb: `T = μN` at gross sliding, stick on reversal | exact (1e-10) |
| Elastic block sliding across an elastic block (2D; 3D hex and tet) | `T/N = μ` at the supports, equilibrium through the interface | within 0.2% (2D), 0.5% (3D) |
| Explicit: elastic bar hits a rigid wall | Contact duration `2L/c`, rebound speed, impulse, energy | 1.5%, 0.3%, exact, 0.001% |
| Explicit: block sliding to rest under gravity and friction | Deceleration `μg`, stopping distance `v₀²/(2μg)` | within 0.6% |

Newton converges quadratically in these problems once the stick/slip pattern settles.

## Notes and limitations

- Use a line search in Newton (see `newton!` in `test/fe_utils.jl`). Changes between
  stick and slip make the residual non-smooth, and full Newton steps can cycle.
- Node-to-segment contact does not transmit a uniform pressure exactly between
  non-matching meshes. A mortar (segment-to-segment) formulation would; it is not
  implemented.
- A penalty method allows a small penetration `f_N / kn`. In explicit analyses the
  contact spring affects the stable time step (`Δt ≤ 2·sqrt(m/kn)` for a node of mass `m`).
- Linear facets only. For higher-order cells the vertex nodes are used.
- Shell surfaces contact on one side and ignore thickness.
- Friction is rate-independent Coulomb with a single coefficient (no static/dynamic
  decay, no viscous term).
