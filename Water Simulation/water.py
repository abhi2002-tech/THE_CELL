import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# PARAMETERS
# ----------------------------
N = 50
box_size = 20.0
dt = 0.002
steps = 3000
temperature = 300

# Physical constants
kB = 0.008314  # kJ/mol·K

# Water (simplified TIP3P-like)
epsilon = 0.65
sigma = 3.15
q_O = -0.834
q_H = 0.417

# ----------------------------
# INITIALIZATION
# ----------------------------
positions = np.random.rand(N, 3) * box_size
velocities = np.random.randn(N, 3)

# scale velocities to temperature
velocities *= np.sqrt(kB * temperature / np.mean(velocities**2))


# ----------------------------
# PERIODIC BOUNDARY
# ----------------------------
def apply_pbc(pos):
    return pos % box_size


# ----------------------------
# FORCE CALCULATION
# ----------------------------
def compute_forces(pos):
    forces = np.zeros_like(pos)

    for i in range(N):
        for j in range(i + 1, N):

            rij = pos[i] - pos[j]

            # minimum image convention
            rij -= box_size * np.round(rij / box_size)

            r = np.linalg.norm(rij)

            if r < 0.1:
                continue

            # Lennard-Jones (oxygen only approximation)
            lj = 4 * epsilon * ((sigma / r)**12 - (sigma / r)**6)

            # Coulomb (simplified)
            coulomb = (q_O * q_O) / r

            force_mag = (48 * epsilon * (sigma**12 / r**13 - 0.5 * sigma**6 / r**7)
                         + coulomb / r)

            force_vec = force_mag * (rij / r)

            forces[i] += force_vec
            forces[j] -= force_vec

    return forces


# ----------------------------
# VELOCITY VERLET INTEGRATION
# ----------------------------
def velocity_verlet(pos, vel):
    forces = compute_forces(pos)

    # update positions
    pos_new = pos + vel * dt + 0.5 * forces * dt**2
    pos_new = apply_pbc(pos_new)

    forces_new = compute_forces(pos_new)

    # update velocities
    vel_new = vel + 0.5 * (forces + forces_new) * dt

    return pos_new, vel_new


# ----------------------------
# TEMPERATURE CONTROL
# ----------------------------
def rescale_velocity(vel):
    current_temp = np.mean(vel**2) / (3 * kB)
    scale = np.sqrt(temperature / current_temp)
    return vel * scale


# ----------------------------
# RADIAL DISTRIBUTION FUNCTION
# ----------------------------
def compute_rdf(pos, bins=50):
    max_r = box_size / 2
    hist = np.zeros(bins)
    dr = max_r / bins

    for i in range(N):
        for j in range(i + 1, N):
            rij = pos[i] - pos[j]
            rij -= box_size * np.round(rij / box_size)
            r = np.linalg.norm(rij)

            if r < max_r:
                bin_index = int(r / dr)
                hist[bin_index] += 2

    r_vals = np.linspace(0, max_r, bins)
    return r_vals, hist


# ----------------------------
# MAIN SIMULATION LOOP
# ----------------------------
trajectory = []

for step in range(steps):
    positions, velocities = velocity_verlet(positions, velocities)

    # thermostat (simple)
    velocities = rescale_velocity(velocities)

    if step % 50 == 0:
        trajectory.append(positions.copy())

    if step % 500 == 0:
        print(f"Step {step}")


# ----------------------------
# ANALYSIS
# ----------------------------
r, g_r = compute_rdf(positions)

plt.plot(r, g_r)
plt.xlabel("Distance (Å)")
plt.ylabel("g(r)")
plt.title("Radial Distribution Function of Water")
plt.show()
