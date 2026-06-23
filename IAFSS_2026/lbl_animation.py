import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from hapi import *
from scipy.constants import k
from scipy.special import wofz
import matplotlib as mpl
import os

# ---------------------------
# FONT
# ---------------------------
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']
mpl.rcParams['mathtext.fontset'] = 'stix'

# ---------------------------
# SETTINGS
# ---------------------------
MOLECULE = 'H2O'
NU_MIN = 2250
NU_MAX = 2270
GRID_POINTS = 1000

TEMPERATURE = 1000.0
T_REF = 296.0
PRESSURE_ATM = 1.0

X_H2O = 0.1  # volume fraction

CHUNK_SIZE = 1
HOLD_FRAMES = 30
MAX_LINES = 2000

LOG_FLOOR = 1e-6

FPS = 25
LINE_STAGE_SECONDS = 10
PAUSE_SECONDS = 5

OUTPUT_FILE = "lbl_voigt_m1_slow.mp4"

# ---------------------------
# CACHE
# ---------------------------
CACHE_DIR = "voigt_cache"
RECOMPUTE_CACHE = False
CACHE_TAG = f"T{TEMPERATURE}_P{PRESSURE_ATM}_X{X_H2O}_2250_2270"

os.makedirs(CACHE_DIR, exist_ok=True)

# ---------------------------
# NUMBER DENSITY (m^-3)
# ---------------------------
P_pa = PRESSURE_ATM * 101325.0
N_total = P_pa / (k * TEMPERATURE)
N = X_H2O * N_total

print(f"N(H2O) = {N:.3e} m^-3")

# ---------------------------
# DATABASE
# ---------------------------
db_begin('HITEMP_data')
fetch(MOLECULE, 1, 1, NU_MIN, NU_MAX)

nu_lines, sw_lines, elower, gamma_air, n_air = getColumns(
    MOLECULE, ['nu', 'sw', 'elower', 'gamma_air', 'n_air']
)

# ---------------------------
# FILTER
# ---------------------------
mask = sw_lines > 1e-25
nu_lines = nu_lines[mask]
sw_lines = sw_lines[mask]
elower = elower[mask]
gamma_air = gamma_air[mask]
n_air = n_air[mask]

if len(nu_lines) > MAX_LINES:
    idx = np.argsort(sw_lines)[-MAX_LINES:]
    nu_lines = nu_lines[idx]
    sw_lines = sw_lines[idx]
    elower = elower[idx]
    gamma_air = gamma_air[idx]
    n_air = n_air[idx]

# ---------------------------
# TEMPERATURE SCALING (stable + physical)
# ---------------------------
def scale_strength(sw, nu, el, T):
    c2 = 1.4387769  # cm*K

    # SAFE partition ratio approximation (avoids HAPI crash)
    Q_ratio = (T_REF / T) ** 1.5

    boltz = np.exp(-c2 * el * (1/T - 1/T_REF))
    stim = (1 - np.exp(-c2 * nu / T)) / (1 - np.exp(-c2 * nu / T_REF))

    return sw * Q_ratio * boltz * stim

sw_scaled = scale_strength(sw_lines, nu_lines, elower, TEMPERATURE)

idx = np.argsort(sw_scaled)[::-1]
nu_lines = nu_lines[idx]
sw_scaled = sw_scaled[idx]
gamma_air = gamma_air[idx]
n_air = n_air[idx]

# ---------------------------
# GRID
# ---------------------------
nu_grid = np.linspace(NU_MIN, NU_MAX, GRID_POINTS)
spectrum = np.zeros_like(nu_grid)

# ---------------------------
# VOIGT
# ---------------------------
def voigt(nu, nu0, sigma, gamma, strength):
    z = ((nu - nu0) + 1j*gamma) / (sigma * np.sqrt(2))
    return strength * np.real(wofz(z)) / (sigma * np.sqrt(2*np.pi))

def doppler_width(nu0, T):
    m = 18.0 / 1000 / 6.022e23
    return nu0 * np.sqrt(2 * k * T * np.log(2) / (m * (3e8)**2))

def lorentz_width(g, n, T, P):
    return g * P * (296.0 / T) ** n

# ---------------------------
# CACHE FUNCTIONS
# ---------------------------
def cache_file(i):
    return os.path.join(CACHE_DIR, f"{CACHE_TAG}_line_{i:05d}.npy")

def get_profile(i):
    fname = cache_file(i)

    if (not RECOMPUTE_CACHE) and os.path.exists(fname):
        return np.load(fname)

    nu0 = nu_lines[i]
    S = sw_scaled[i]

    sigma = doppler_width(nu0, TEMPERATURE)
    gamma = lorentz_width(gamma_air[i], n_air[i], TEMPERATURE, PRESSURE_ATM)

    prof = voigt(nu_grid, nu0, sigma, gamma, S)

    # cm-based intensity → m²
    prof *= 1e-4

    np.save(fname, prof)
    return prof

# ---------------------------
# PRECOMPUTE CACHE
# ---------------------------
print("Building cache...")
for i in range(len(nu_lines)):
    get_profile(i)
print("Cache ready.")

# ---------------------------
# TIMING
# ---------------------------
line_stage_frames = LINE_STAGE_SECONDS * FPS
pause_frames = PAUSE_SECONDS * FPS

n_updates = len(nu_lines) // CHUNK_SIZE
lbl_frames = n_updates * HOLD_FRAMES

total_frames = line_stage_frames + pause_frames + lbl_frames

# ---------------------------
# FIGURE
# ---------------------------
fig, ax = plt.subplots(figsize=(10, 5))

line_plot = None
highlight = None

# ---------------------------
# UPDATE
# ---------------------------
def update(frame):
    global spectrum, line_plot, highlight

    # ---------------- Stage 1 ----------------
    if frame < line_stage_frames:
        frac = frame / line_stage_frames
        n_vis = int(frac * len(nu_lines))

        ax.clear()
        ax.set_xlim(NU_MIN, NU_MAX)
        ax.set_ylim(0, 1)
        ax.set_title("Line Positions")

        for i in range(n_vis):
            ax.axvline(nu_lines[i], color='black', lw=0.5, alpha=0.6)

        return []

    # ---------------- Stage 2 ----------------
    elif frame < line_stage_frames + pause_frames:
        ax.clear()
        ax.set_xlim(NU_MIN, NU_MAX)
        ax.set_ylim(0, 1)
        ax.set_title("Line Positions")

        for nu0 in nu_lines:
            ax.axvline(nu0, color='black', lw=0.5, alpha=0.6)

        return []

    # ---------------- Stage 3a ----------------
    
    elif frame < line_stage_frames + pause_frames + 1:
        lbl_frame = frame - line_stage_frames - pause_frames

        step = lbl_frame // HOLD_FRAMES
        start = step * CHUNK_SIZE

        if start < len(nu_lines):
            contrib = get_profile(start)
            spectrum += (N * contrib) / HOLD_FRAMES

        if lbl_frame == 0:
            ax.clear()
            ax.set_xlim(NU_MIN, NU_MAX)
            ax.set_yscale('log')
            ax.set_xlabel("Wavenumber (cm$^{-1}$)", fontsize=14)
            ax.set_ylabel("Absorption coefficient (m$^{-1}$)", fontsize=14)
            ax.set_title("H$_2$O Voigt LBL Spectrum",  fontsize=14)

            line_plot, = ax.plot(nu_grid, spectrum, lw=1.2)
            highlight = ax.axvline(nu_lines[0], color='red', alpha=0.7)

        y = np.maximum(spectrum, LOG_FLOOR)
        line_plot.set_ydata(y)

        ax.set_ylim(LOG_FLOOR, np.max(y) * 10)
        ax.set_ylim(LOG_FLOOR, np.max(y) * 10)

        if start < len(nu_lines):
            highlight.set_xdata([nu_lines[start]])

        return line_plot, highlight
        
    # Stage 3b--------------------
    elif frame < line_stage_frames + pause_frames + 1 + 3*pause_frames:
        lbl_frame = frame - line_stage_frames - pause_frames
        return[]

    else:
        lbl_frame = frame - line_stage_frames - pause_frames

        step = lbl_frame // HOLD_FRAMES
        start = step * CHUNK_SIZE

        if start < len(nu_lines):
            contrib = get_profile(start)
            spectrum += (N * contrib) / HOLD_FRAMES

        if lbl_frame == 0:
            ax.clear()
            ax.set_xlim(NU_MIN, NU_MAX)
            ax.set_yscale('log')
            ax.set_xlabel("Wavenumber (cm$^{-1}$)", fontsize=14)
            ax.set_ylabel("Absorption coefficient (m$^{-1}$)", fontsize=14)
            ax.set_title("H$_2$O Voigt LBL Spectrum",  fontsize=14)

            line_plot, = ax.plot(nu_grid, spectrum, lw=1.2)
            highlight = ax.axvline(nu_lines[0], color='red', alpha=0.7)

        y = np.maximum(spectrum, LOG_FLOOR)
        line_plot.set_ydata(y)

        ax.set_ylim(LOG_FLOOR, np.max(y) * 10)

        if start < len(nu_lines):
            highlight.set_xdata([nu_lines[start]])

        return line_plot, highlight

# ---------------------------
# ANIMATION
# ---------------------------
ani = FuncAnimation(
    fig,
    update,
    frames=total_frames,
    interval=1000 / FPS,
    blit=False
)

# ---------------------------
# SAVE
# ---------------------------
print("Saving...")
writer = FFMpegWriter(fps=FPS)
ani.save(OUTPUT_FILE, writer=writer, dpi=200)

plt.close(fig)

print("Done:", OUTPUT_FILE)

# =========================
# HAPI REFERENCE
# =========================
nu_ref, alpha_ref = absorptionCoefficient_Voigt(
    SourceTables=MOLECULE,
    WavenumberGrid=nu_grid,
    HITRAN_units=False,
    Environment={
        'T': TEMPERATURE,
        'p': PRESSURE_ATM
    }
)

# Apply same mole fraction
alpha_ref *= X_H2O
alpha_ref *= 100.0  # Convect to m-1

# =========================
# GLOBAL COMPARISON
# =========================
ratio = spectrum / alpha_ref

print("\n--- GLOBAL CHECK ---")
print("Mean ratio:", np.nanmean(ratio))
print("Median ratio:", np.nanmedian(ratio))
print("Max ratio:", np.nanmax(ratio))


# =========================
# PICK A FEW STRONG LINES
# =========================
print("\n--- LOCAL LINE CHECK ---")

WINDOW = 0.2  # cm^-1 window around line

for i in range(5):
    nu0 = nu_lines[i]

    # find indices near this line
    mask = (nu_grid > nu0 - WINDOW) & (nu_grid < nu0 + WINDOW)

    my_peak = np.max(spectrum[mask])
    ref_peak = np.max(alpha_ref[mask])

    my_area = np.trapz(spectrum[mask], nu_grid[mask])
    ref_area = np.trapz(alpha_ref[mask], nu_grid[mask])

    print(f"\nLine {i}: nu0 = {nu0:.3f}")
    print(f"Peak ratio: {my_peak/ref_peak:.3f}")
    print(f"Area ratio: {my_area/ref_area:.3f}")
    
