import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar

def system_odes(rho, y, R, sigma, n, M, g, interaction_type='charged', **params):
    """
    System of first-order ODEs for COMPLETE Forcada equation

    Equation (4.9) from Forcada et al.:
    z''(ρ) = (1 + [z'(ρ)]²)^(3/2) · [nMgz(ρ) + nv(r(ρ))]/σ - z'(ρ)(1 + [z'(ρ)]²)/ρ

    Parameters:
    -----------
    rho : float
        Radial coordinate (distance from symmetry axis)
    y : array [z, z']
        State vector: height and slope
    R : float
        Particle height above unperturbed surface
    sigma : float
        Surface tension
    n : float
        Number density of liquid molecules
    M : float
        Mass of liquid molecules
    g : float
        Gravitational acceleration (CORRECTED to 1.08e-22 a.u.)
    interaction_type : str
        'charged' or 'neutral'
    params : dict
        Q, alpha for charged; A for neutral
    """
    z = y[0]      # Height of surface at radial position rho
    z_prime = y[1]  # Slope dz/drho

    # Calculate distance from particle to surface point at (rho, z)
    # The particle is at position (0, 0, R) in cylindrical coordinates
    r = np.sqrt(rho**2 + (R - z)**2)

    # TERM 1: Particle-liquid interaction potential v(r)
    # This is the attractive force pulling the liquid toward the particle
    if interaction_type == 'charged':
        # Charged particle induces dipoles in liquid molecules
        # v(r) = -αQ²/(2r⁴) from equation (2a)
        Q = params.get('Q', 1.0)  # Particle charge
        alpha = params.get('alpha', 1.37)  # Molecular polarizability
        v_r = -alpha * Q**2 / (2 * r**4)
    elif interaction_type == 'neutral':
        # van der Waals interaction for neutral particle
        # v(r) = -A/r⁶ from equation (2b)
        A = params.get('A', 1.7)  # van der Waals coefficient
        v_r = -A / r**6
    else:
        v_r = 0

    # TERM 2: Gravitational potential energy
    # Mg·z represents the gravitational energy of liquid raised to height z
    gravity_term = M * g * z

    # TERM 3: Combined forcing term (interaction + gravity)
    # Multiplied by number density n to account for all molecules
    # Divided by surface tension σ to make dimensionless
    forcing_term = n * (gravity_term + v_r) / sigma

    # TERM 4: Surface tension curvature term
    # This comes from the Laplace pressure: depends on 1/ρ and curvature
    # Handle singularity at ρ=0 using L'Hôpital's rule
    if rho < 1e-10:
        # At ρ=0, by symmetry z'(0)=0
        # Applying L'Hôpital's rule: lim(ρ→0) z'/ρ = z''(0)/1 = z''(0)
        # But we're solving for z'', so we set this term to 0 at the axis
        curvature_term = 0
    else:
        # Full expression: -z'(1 + z'²)/ρ
        curvature_term = -z_prime * (1 + z_prime**2) / rho

    # COMPLETE DIFFERENTIAL EQUATION for z''(ρ)
    # The factor (1 + z'²)^(3/2) accounts for the slope of the surface
    # affecting how forces project onto the normal direction
    z_double_prime = (1 + z_prime**2)**(3/2) * forcing_term + curvature_term

    # Return derivatives for ODE solver: [dz/drho, d²z/drho²]
    return [z_prime, z_double_prime]


def solve_forcada_complete(Z0, R, sigma, n, M, g,
                           interaction_type='charged',
                           rho_max=200, n_points=2000, **params):
    """
    Solve complete Forcada equation with gravity and particle interaction

    Uses shooting method:
    - Guess initial height Z0 = z(0)
    - Integrate forward with z'(0) = 0 (symmetry condition)
    - Check if solution satisfies z(∞) → 0

    Parameters:
    -----------
    Z0 : float
        Initial height z(0) - the shooting parameter
    R : float
        Particle height above unperturbed surface
    sigma : float
        Surface tension
    n : float
        Number density of molecules
    M : float
        Molecular mass
    g : float
        Gravitational acceleration
    interaction_type : str
        'charged' or 'neutral'

    Returns:
    --------
    rho, z, z_prime : arrays
        Radial coordinate, height profile, and slope
    success : bool
        Whether integration was successful
    """
    # BOUNDARY CONDITIONS:
    # z(0) = Z0 (shooting parameter - we adjust this to find valid solution)
    # z'(0) = 0 (symmetry: surface is horizontal at axis)
    # z(∞) → 0 (surface becomes flat far from particle)
    y0 = [Z0, 0]

    # Integration range: from axis to large radius
    rho_span = (1e-6, rho_max)  # Start slightly above 0 to avoid singularity
    rho_eval = np.linspace(1e-6, rho_max, n_points)

    # Solve using adaptive Runge-Kutta method (RK45)
    # High tolerance for accuracy
    sol = solve_ivp(
        lambda t, y: system_odes(t, y, R, sigma, n, M, g, interaction_type, **params),
        rho_span, y0, t_eval=rho_eval,
        method='RK45', rtol=1e-8, atol=1e-10,
        max_step=1.0  # Limit step size for better stability
    )

    return sol.t, sol.y[0], sol.y[1], sol.success


def objective_function(Z0, R, sigma, n, M, g, **params):
    """
    Objective function for the shooting method.

    Parameters:
    -----------
    Z0 : float
        Initial guess for surface height at origin z(0)
    R, sigma, n, M, g, params :
        Physical parameters passed to the ODE solver

    Returns:
    --------
    error : float
        Value of z at rho_max. For a correct solution, this should be close to 0.
    """
    # We don't need the full profile here, just the final point
    # Reduce n_points for faster evaluation during root finding
    local_params = params.copy()
    local_params['n_points'] = 500  # Use fewer points for speed

    rho, z, z_prime, success = solve_forcada_complete(
        Z0, R, sigma, n, M, g,
        **local_params
    )

    if success:
        return z[-1]
    else:
        # If integration fails, return a large value to guide the solver away
        return 1e6

def solve_iterative_shooting(R, sigma, n, M, g, **params):
    """
    Finds the correct initial condition Z0 using an iterative shooting method.

    Parameters:
    -----------
    R : float
        Particle height
    sigma, n, M, g, params :
        Physical parameters for the system

    Returns:
    --------
    result : tuple
        (rho, z, z_prime, success) from the final ODE solution, or None if root finding fails.
    """
    # Bracket for the root-finding algorithm.
    # We expect Z0 to be positive but less than R.
    bracket = [0.01, R * 0.9]

    try:
        # Use a root-finding algorithm (Brent's method) to find Z0
        # such that the objective function is zero.
        # Wrap the objective function in a lambda to correctly pass the **params
        func_to_solve = lambda Z0: objective_function(Z0, R, sigma, n, M, g, **params)
        sol = root_scalar(
            func_to_solve,
            bracket=bracket,
            method='brentq',
            xtol=1e-10  # Tolerance for convergence
        )

        if sol.converged:
            Z0_optimal = sol.root
            # Now, solve one last time with the optimal Z0 to get the full profile
            return solve_forcada_complete(Z0_optimal, R, sigma, n, M, g, **params)
        else:
            return None, None, None, False

    except ValueError:
        # This can happen if the bracket is invalid (e.g., f(a) and f(b) have the same sign)
        return None, None, None, False

# ============================================================================
# PHYSICAL PARAMETERS FOR LIQUID HELIUM (from Table I, in atomic units)
# ============================================================================

# Helium atom properties
alpha_He = 1.37          # Polarizability (a.u.)
M_He = 7.30e3            # Atomic mass (a.u.)

# Liquid helium properties at 1.7 K
n_He = 3.12e-3           # Number density (a.u.^-3)
sigma_He = 2.25e-7       # Surface tension (a.u.) - CORRECTED!

# Gravitational acceleration (a.u.) - CORRECTED!
# g = 9.81 m/s² = 1.08 × 10^-22 a.u.
g_au = 1.08e-22          # In atomic units

# van der Waals coefficient for He-He
A_He = 1.7               # (a.u.)

# Particle charge
Q = 1.0                  # Unit charge

# ============================================================================
# PART 1: SOLVE FOR MULTIPLE R VALUES (20 to 50 a.u.)
# ============================================================================
print("=" * 70)
print("SOLVING FORCADA EQUATION WITH CORRECTED GRAVITY")
print("=" * 70)
print(f"Liquid: Helium at 1.7 K")
print(f"Surface tension σ = {sigma_He:.2e} a.u.")
print(f"Number density n = {n_He:.2e} a.u.^-3")
print(f"Molecular mass M = {M_He:.2e} a.u.")
print(f"Gravity g = {g_au:.2e} a.u. (CORRECTED!)")
print(f"Particle charge Q = {Q}")
print("=" * 70)

# Define range of R values from 20 to 50 a.u.
R_values = np.linspace(20, 50, 7)  # 7 values from 20 to 50

# Store results
profiles = {}
z0_values = []
R_success = []

print("\nSolving for different particle heights R:")
print("-" * 70)

# Iteratively solve for each R value using the shooting method
for R in R_values:
    rho, z, z_prime, success = solve_iterative_shooting(
        R, sigma=sigma_He, n=n_He, M=M_He, g=g_au,
        interaction_type='charged', Q=Q, alpha=alpha_He,
        rho_max=300, n_points=3000
    )

    if success:
        profiles[R] = (rho, z, z_prime)
        z0_values.append(z[0])
        R_success.append(R)
        print(f"R = {R:5.1f} a.u.: Found z(0) = {z[0]:7.3f} a.u. [SUCCESS]")
    else:
        print(f"R = {R:5.1f} a.u.: Solution not found (root-finding failed)")

print("-" * 70)

# ============================================================================
# PLOT 1: SURFACE PROFILES FOR DIFFERENT R
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(15, 11))

# Subplot 1a: Full profiles
ax1 = axes[0, 0]
colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(R_success)))

for R, color in zip(R_success, colors):
    rho, z, z_prime = profiles[R]
    ax1.plot(rho, z, label=f'R = {R:.1f} a.u.', color=color, linewidth=2.5)

ax1.set_xlabel('ρ (radial distance) [a.u.]', fontsize=13, fontweight='bold')
ax1.set_ylabel('z(ρ) (surface height) [a.u.]', fontsize=13, fontweight='bold')
ax1.set_title('Surface Profiles for Different Particle Heights\n(Charged Particle + Gravity)',
              fontsize=14, fontweight='bold')
ax1.legend(fontsize=10, loc='best')
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.axhline(y=0, color='k', linestyle='-', alpha=0.5, linewidth=1.5)

# Subplot 1b: Close-up near origin
ax2 = axes[0, 1]
for R, color in zip(R_success, colors):
    rho, z, z_prime = profiles[R]
    # Plot only first 500 points for close-up
    idx_close = rho < 50  # Within 50 a.u.
    ax2.plot(rho[idx_close], z[idx_close], color=color, linewidth=2.5, label=f'R = {R:.1f}')

ax2.set_xlabel('ρ [a.u.]', fontsize=13, fontweight='bold')
ax2.set_ylabel('z(ρ) [a.u.]', fontsize=13, fontweight='bold')
ax2.set_title('Close-up: "Flat Top" Feature', fontsize=14, fontweight='bold')
ax2.legend(fontsize=9, loc='best')
ax2.grid(True, alpha=0.3, linestyle='--')

# ============================================================================
# PLOT 2: z(0) vs R - THE KEY RESULT
# ============================================================================
ax3 = axes[1, 0]

if len(R_success) > 0:
    ax3.plot(R_success, z0_values, 'o-', color='darkblue',
             linewidth=3, markersize=10, markerfacecolor='cyan',
             markeredgecolor='darkblue', markeredgewidth=2)

    ax3.set_xlabel('R (particle height) [a.u.]', fontsize=13, fontweight='bold')
    ax3.set_ylabel('z(0) (maximum surface deformation) [a.u.]', fontsize=13, fontweight='bold')
    ax3.set_title('Surface Deformation vs Particle Height', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3, linestyle='--')

    # Add annotations
    for R, z0 in zip(R_success, z0_values):
        ax3.annotate(f'({R:.1f}, {z0:.2f})',
                    xy=(R, z0), xytext=(5, 5),
                    textcoords='offset points', fontsize=9, alpha=0.7)

# Subplot 1d: Slope profiles
ax4 = axes[1, 1]
for R, color in zip(R_success, colors):
    rho, z, z_prime = profiles[R]
    ax4.plot(rho, z_prime, color=color, linewidth=2.5, label=f'R = {R:.1f}')

ax4.set_xlabel('ρ [a.u.]', fontsize=13, fontweight='bold')
ax4.set_ylabel("z'(ρ) (slope)", fontsize=13, fontweight='bold')
ax4.set_title('Surface Slope Profiles', fontsize=14, fontweight='bold')
ax4.legend(fontsize=9, loc='best')
ax4.grid(True, alpha=0.3, linestyle='--')
ax4.axhline(y=0, color='k', linestyle='-', alpha=0.5, linewidth=1.5)

plt.tight_layout()
plt.show()

# ============================================================================
# ANALYSIS AND INTERPRETATION
# ============================================================================
print("\n" + "=" * 70)
print("ANALYSIS:")
print("=" * 70)

if len(R_success) > 1:
    # Calculate ratio z(0)/R
    ratios = [z0/R for z0, R in zip(z0_values, R_success)]
    print(f"z(0)/R ratio ranges from {min(ratios):.3f} to {max(ratios):.3f}")
    print(f"Average z(0)/R = {np.mean(ratios):.3f}")

    # Check for critical distance R*
    print(f"\nFrom paper: R* ≈ 73 a.u. for unit charge + He")
    print(f"Our R range: {min(R_success):.1f} to {max(R_success):.1f} a.u.")

    if max(R_success) < 73:
        print("All values are below R* - we're in the strong interaction regime")

print("\n" + "=" * 70)
print("Note: These Z0 values were found using an iterative shooting method")
print("to ensure that the boundary condition z(∞) -> 0 is met.")
print("=" * 70)
