"""
Interactive Quantum Dashboard - Notebook/Code Interpreter Style

Provides an interactive widget interface for quantum simulations using
matplotlib widgets (works in Jupyter, code interpreters, and locally).

Usage in notebook:
    %matplotlib widget  # For interactive plots (Jupyter)
    from src.dashboard_widgets import run_notebook_demo
    run_notebook_demo()

Or use the WidgetDashboard class directly:
    from src.dashboard_widgets import WidgetDashboard
    dash = WidgetDashboard()
    dash.show()
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, RadioButtons
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import FancyBboxPatch
import matplotlib.gridspec as gridspec

# Add src to path for imports
sys.path.insert(0, os.path.dirname(__file__))

from circuits import (
    StateVector, create_bell, create_circuit, grover_search,
    measure, noise_model, get_bloch_coordinates
)
from molecules import (
    get_hamiltonian, hardware_efficient_ansatz,
    expectation_value, run_vqe
)


# ==============================================================================
# WIDGET DASHBOARD CLASS
# ==============================================================================

class WidgetDashboard:
    """
    Interactive quantum simulator dashboard with matplotlib widgets.

    Features:
        - Algorithm selection (Bell, GHZ, Grover, VQE)
        - Parameter controls (qubits, target, molecule, depth, shots)
        - Real-time plotting (histogram, Bloch sphere, convergence)
        - Export results button

    Usage:
        dash = WidgetDashboard()
        dash.show()  # Opens interactive window
    """

    # Color scheme
    COLORS = {
        'primary': '#2E86AB',
        'secondary': '#A23B72',
        'accent': '#F18F01',
        'background': '#F5F5F5',
        'text': '#333333',
        'success': '#28A745',
        'bars': '#4A90E2'
    }

    def __init__(self, figsize=(14, 9)):
        """Initialize the dashboard."""
        self.figsize = figsize
        self.algorithm = "bell"
        self.n_qubits = 2
        self.target = 0
        self.molecule = "H2"
        self.depth = 3
        self.shots = 1024
        self.noise = 0.0

        # Store last result
        self.last_result = None
        self.last_plots = {}

        # Create figure
        self.fig = plt.figure(figsize=self.figsize, facecolor=self.COLORS['background'])
        self.fig.suptitle('Quantum Simulator Dashboard', fontsize=16,
                         fontweight='bold', color=self.COLORS['text'], y=0.98)

        # Setup layout
        self._setup_layout()
        self._setup_widgets()

        # Initial run
        self._run_simulation()

    def _setup_layout(self):
        """Setup the figure layout with plot areas and control panel."""
        # Grid layout: plots on left, controls on right
        gs = gridspec.GridSpec(3, 2, width_ratios=[2, 1],
                               height_ratios=[1, 1, 0.3],
                               figure=self.fig, left=0.05, right=0.95,
                               top=0.92, bottom=0.05, wspace=0.15, hspace=0.25)

        # Plot areas
        self.ax_main = self.fig.add_subplot(gs[0, 0])
        self.ax_bloch = self.fig.add_subplot(gs[0, 1], projection='3d')
        self.ax_convergence = self.fig.add_subplot(gs[1, :])

        # Initial styling
        for ax in [self.ax_main, self.ax_convergence]:
            ax.set_facecolor('#FAFAFA')

        # Control panel area (right side)
        self.ax_controls = self.fig.add_axes([0.68, 0.05, 0.28, 0.85])
        self.ax_controls.set_axis_off()
        self.ax_controls.set_facecolor(self.COLORS['background'])

    def _setup_widgets(self):
        """Setup interactive widgets."""
        ctrl_x = 0.02
        ctrl_width = 0.96
        y_start = 0.95
        y_spacing = 0.08

        # Algorithm selector
        self.ax_algo = self.fig.add_axes([ctrl_x, y_start, ctrl_width, 0.06])
        self.radio_algo = RadioButtons(
            self.ax_algo,
            ['bell', 'ghz', 'grover', 'vqe'],
            active=0,
            activecolor=self.COLORS['primary']
        )
        self.radio_algo.on_clicked(self._on_algorithm_change)
        self._style_radio(self.radio_algo, "Algorithm")

        # Qubits slider
        y_start -= y_spacing
        self.ax_qubits = self.fig.add_axes([ctrl_x, y_start, ctrl_width, 0.04])
        self.slider_qubits = Slider(
            self.ax_qubits, 'Qubits', 2, 6, valinit=2, valstep=1,
            color=self.COLORS['primary']
        )
        self.slider_qubits.on_changed(self._on_param_change)
        self._style_slider(self.slider_qubits)

        # Target slider (for Grover)
        y_start -= y_spacing
        self.ax_target = self.fig.add_axes([ctrl_x, y_start, ctrl_width, 0.04])
        self.slider_target = Slider(
            self.ax_target, 'Target', 0, 3, valinit=0, valstep=1,
            color=self.COLORS['secondary']
        )
        self.slider_target.on_changed(self._on_param_change)
        self._style_slider(self.slider_target)

        # Molecule selector
        y_start -= y_spacing
        self.ax_mol = self.fig.add_axes([ctrl_x, y_start, ctrl_width, 0.06])
        self.radio_mol = RadioButtons(
            self.ax_mol,
            ['H2', 'H2_stretched', 'caffeine_proxy'],
            active=0,
            activecolor=self.COLORS['secondary']
        )
        self.radio_mol.on_clicked(self._on_molecule_change)
        self._style_radio(self.radio_mol, "Molecule")

        # Depth slider
        y_start -= y_spacing
        self.ax_depth = self.fig.add_axes([ctrl_x, y_start, ctrl_width, 0.04])
        self.slider_depth = Slider(
            self.ax_depth, 'Depth', 1, 5, valinit=3, valstep=1,
            color=self.COLORS['accent']
        )
        self.slider_depth.on_changed(self._on_param_change)
        self._style_slider(self.slider_depth)

        # Shots slider
        y_start -= y_spacing
        self.ax_shots = self.fig.add_axes([ctrl_x, y_start, ctrl_width, 0.04])
        self.slider_shots = Slider(
            self.ax_shots, 'Shots', 100, 5000, valinit=1024, valstep=100,
            color=self.COLORS['primary']
        )
        self.slider_shots.on_changed(self._on_param_change)
        self._style_slider(self.slider_shots)

        # Noise slider
        y_start -= y_spacing
        self.ax_noise = self.fig.add_axes([ctrl_x, y_start, ctrl_width, 0.04])
        self.slider_noise = Slider(
            self.ax_noise, 'Noise', 0.0, 0.2, valinit=0.0,
            color=self.COLORS['secondary']
        )
        self.slider_noise.on_changed(self._on_param_change)
        self._style_slider(self.slider_noise)

        # Run button
        y_start -= y_spacing
        self.ax_run = self.fig.add_axes([ctrl_x, y_start, ctrl_width, 0.06])
        self.btn_run = Button(self.ax_run, 'Run Simulation',
                             color=self.COLORS['success'],
                             hovercolor='#218838')
        self.btn_run.label.set_color('white')
        self.btn_run.label.set_fontweight('bold')
        self.btn_run.on_clicked(self._on_run_click)

        # Export button
        y_start -= y_spacing * 1.2
        self.ax_export = self.fig.add_axes([ctrl_x, y_start, ctrl_width, 0.05])
        self.btn_export = Button(self.ax_export, 'Export Results',
                                color=self.COLORS['accent'],
                                hovercolor='#E07A00')
        self.btn_export.label.set_color('white')
        self.btn_export.label.set_fontweight('bold')
        self.btn_export.on_clicked(self._on_export_click)

        # Info text
        y_start -= y_spacing * 1.5
        self.ax_info = self.fig.add_axes([ctrl_x, y_start, ctrl_width, 0.15])
        self.ax_info.set_axis_off()
        self.info_text = self.ax_info.text(0, 1, '', transform=self.ax_info.transAxes,
                                           fontsize=9, verticalalignment='top',
                                           color=self.COLORS['text'])

        # Update widget visibility based on algorithm
        self._update_widget_visibility()

    def _style_slider(self, slider):
        """Apply consistent styling to sliders."""
        slider.label.set_fontsize(10)
        slider.label.set_fontweight('bold')
        slider.valtext.set_fontsize(9)

    def _style_radio(self, radio, label):
        """Apply consistent styling to radio buttons."""
        for label_obj in radio.labels:
            label_obj.set_fontsize(9)
        # Add title
        radio.ax.set_title(label, fontsize=10, fontweight='bold', pad=5)

    def _update_widget_visibility(self):
        """Show/hide widgets based on selected algorithm."""
        # All algorithms use qubits and noise
        self.ax_qubits.set_visible(True)
        self.ax_noise.set_visible(True)

        if self.algorithm == "grover":
            self.ax_target.set_visible(True)
            self.ax_mol.set_visible(False)
            self.ax_depth.set_visible(False)
            # Update target max
            max_target = 2 ** self.n_qubits - 1
            self.slider_target.valmax = max_target
            if self.slider_target.val > max_target:
                self.slider_target.set_val(0)

        elif self.algorithm == "vqe":
            self.ax_target.set_visible(False)
            self.ax_mol.set_visible(True)
            self.ax_depth.set_visible(True)

        else:  # bell, ghz
            self.ax_target.set_visible(False)
            self.ax_mol.set_visible(False)
            self.ax_depth.set_visible(False)

    def _on_algorithm_change(self, val):
        """Handle algorithm selection change."""
        self.algorithm = val
        self._update_widget_visibility()
        self._run_simulation()

    def _on_molecule_change(self, val):
        """Handle molecule selection change."""
        self.molecule = val
        if self.algorithm == "vqe":
            self._run_simulation()

    def _on_param_change(self, val):
        """Handle parameter slider change."""
        self.n_qubits = int(self.slider_qubits.val)
        self.target = int(self.slider_target.val)
        self.depth = int(self.slider_depth.val)
        self.shots = int(self.slider_shots.val)
        self.noise = self.slider_noise.val

        # Update target max if needed
        if self.algorithm == "grover":
            max_target = 2 ** self.n_qubits - 1
            self.slider_target.valmax = max_target

    def _on_run_click(self, event):
        """Handle run button click."""
        self._run_simulation()

    def _on_export_click(self, event):
        """Handle export button click."""
        if self.last_result is not None:
            self._export_results()

    def _run_simulation(self):
        """Run the simulation based on current parameters."""
        # Update parameters from widgets
        self.n_qubits = int(self.slider_qubits.val)
        self.target = int(self.slider_target.val)
        self.depth = int(self.slider_depth.val)
        self.shots = int(self.slider_shots.val)
        self.noise = self.slider_noise.val

        # Clear previous plots
        self.ax_main.clear()
        self.ax_bloch.clear()
        self.ax_convergence.clear()

        # Reset styling
        self.ax_main.set_facecolor('#FAFAFA')
        self.ax_convergence.set_facecolor('#FAFAFA')

        try:
            if self.algorithm == "bell":
                result = self._run_bell()
            elif self.algorithm == "ghz":
                result = self._run_ghz()
            elif self.algorithm == "grover":
                result = self._run_grover()
            elif self.algorithm == "vqe":
                result = self._run_vqe()
            else:
                result = None

            self.last_result = result
            self._update_info_text(result)

        except Exception as e:
            self._show_error(str(e))

        self.fig.canvas.draw_idle()

    def _run_bell(self):
        """Run Bell state simulation."""
        state_amps = create_bell()
        state = StateVector(2, state_amps)
        probs = state.probabilities()
        counts = measure(state, shots=self.shots)

        # Plot histogram
        self._plot_histogram(probs, "Bell State (|00> + |11>)/sqrt(2)")

        # Plot Bloch sphere
        self._plot_bloch_sphere(state, 0, "Qubit 0")

        # Hide convergence plot
        self.ax_convergence.set_axis_off()
        self.ax_convergence.text(0.5, 0.5, 'Bell State\nEntangled Pair',
                                ha='center', va='center', fontsize=12,
                                transform=self.ax_convergence.transAxes)

        return {
            "algorithm": "bell",
            "probabilities": probs,
            "counts": counts,
            "state": state
        }

    def _run_ghz(self):
        """Run GHZ state simulation."""
        circuit = create_circuit("ghz", n_qubits=self.n_qubits)
        state = circuit["state"]
        probs = state.probabilities()
        counts = measure(state, shots=self.shots)

        # Plot histogram
        self._plot_histogram(probs, f"GHZ State ({self.n_qubits} Qubits)")

        # Plot Bloch sphere
        self._plot_bloch_sphere(state, 0, "Qubit 0")

        # Hide convergence plot
        self.ax_convergence.set_axis_off()
        self.ax_convergence.text(0.5, 0.5, f'GHZ State\n{self.n_qubits}-Qubit Entanglement',
                                ha='center', va='center', fontsize=12,
                                transform=self.ax_convergence.transAxes)

        return {
            "algorithm": "ghz",
            "n_qubits": self.n_qubits,
            "probabilities": probs,
            "counts": counts,
            "state": state
        }

    def _run_grover(self):
        """Run Grover's search."""
        state, history = grover_search(
            n_qubits=self.n_qubits,
            target=self.target,
            noise_level=self.noise
        )
        probs = state.probabilities()
        counts = measure(state, shots=self.shots)

        target_prob = probs[self.target]

        # Plot histogram with highlighted target
        self._plot_histogram(probs, f"Grover Search (target: |{format(self.target, f'0{self.n_qubits}b')}>)",
                            highlight=self.target)

        # Plot Bloch sphere
        self._plot_bloch_sphere(state, 0, "Qubit 0")

        # Plot convergence
        if history:
            iterations = [h["iteration"] for h in history]
            target_probs = [h["target_prob"] for h in history]

            self.ax_convergence.plot(iterations, target_probs, 'o-',
                                   color=self.COLORS['primary'],
                                   linewidth=2, markersize=6)
            self.ax_convergence.axhline(y=1/2**self.n_qubits, color='red',
                                       linestyle='--', alpha=0.5,
                                       label='Random (1/N)')
            self.ax_convergence.axhline(y=target_prob, color='green',
                                       linestyle='--', alpha=0.5,
                                       label=f'Final ({target_prob:.3f})')
            self.ax_convergence.set_xlabel('Iteration', fontweight='bold')
            self.ax_convergence.set_ylabel('Target Probability', fontweight='bold')
            self.ax_convergence.set_title('Grover Convergence', fontweight='bold')
            self.ax_convergence.legend(loc='lower right')
            self.ax_convergence.grid(True, alpha=0.3)
            self.ax_convergence.set_facecolor('#FAFAFA')

        return {
            "algorithm": "grover",
            "n_qubits": self.n_qubits,
            "target": self.target,
            "target_probability": target_prob,
            "probabilities": probs,
            "counts": counts,
            "history": history,
            "state": state
        }

    def _run_vqe(self):
        """Run VQE simulation."""
        # Note: Using lower iterations for interactive responsiveness
        result = run_vqe(
            molecule=self.molecule,
            depth=self.depth,
            shots=self.shots,
            max_iter=50
        )

        probs = result["probs"]
        energy = result["energy"]
        convergence = result["convergence"]

        # Plot histogram
        self._plot_histogram(probs, f"VQE Final State ({self.molecule})")

        # Plot Bloch sphere
        state = StateVector(result["n_qubits"], probs)
        self._plot_bloch_sphere(state, 0, "Qubit 0")

        # Plot convergence
        if convergence:
            iterations = range(1, len(convergence) + 1)
            self.ax_convergence.plot(iterations, convergence, 'o-',
                                   color=self.COLORS['secondary'],
                                   linewidth=2, markersize=4)
            self.ax_convergence.axhline(y=result["reference_energy"],
                                       color='green', linestyle='--',
                                       label=f'FCI: {result["reference_energy"]:.3f} Ha')
            self.ax_convergence.axhline(y=energy, color='red',
                                       linestyle='--', label=f'VQE: {energy:.3f} Ha')
            self.ax_convergence.set_xlabel('Iteration', fontweight='bold')
            self.ax_convergence.set_ylabel('Energy (Hartree)', fontweight='bold')
            self.ax_convergence.set_title(f'VQE Convergence - {self.molecule}',
                                         fontweight='bold')
            self.ax_convergence.legend(loc='upper right')
            self.ax_convergence.grid(True, alpha=0.3)
            self.ax_convergence.set_facecolor('#FAFAFA')

        return {
            "algorithm": "vqe",
            "molecule": self.molecule,
            "depth": self.depth,
            "energy": energy,
            "n_qubits": result["n_qubits"],
            "probabilities": probs,
            "convergence": convergence,
            **result
        }

    def _plot_histogram(self, probs, title, highlight=None):
        """Plot measurement probability histogram."""
        n_states = len(probs)
        n_qubits = int(np.log2(n_states))
        labels = [format(i, f'0{n_qubits}b') for i in range(n_states)]

        colors = [self.COLORS['accent'] if i == highlight else self.COLORS['bars']
                 for i in range(n_states)]

        bars = self.ax_main.bar(range(n_states), probs, color=colors,
                               alpha=0.8, edgecolor='white', linewidth=1)

        self.ax_main.set_xlabel('Basis State', fontweight='bold')
        self.ax_main.set_ylabel('Probability', fontweight='bold')
        self.ax_main.set_title(title, fontweight='bold')
        self.ax_main.set_xticks(range(n_states))
        self.ax_main.set_xticklabels(labels, rotation=45, ha='right')
        self.ax_main.set_ylim([0, max(1.0, np.max(probs) * 1.15)])
        self.ax_main.grid(axis='y', alpha=0.3)

        # Add value labels
        for i, (bar, prob) in enumerate(zip(bars, probs)):
            if prob > 0.01:
                self.ax_main.text(bar.get_x() + bar.get_width()/2,
                                 bar.get_height() + 0.02,
                                 f'{prob:.3f}', ha='center',
                                 fontsize=8, fontweight='bold')

    def _plot_bloch_sphere(self, state, qubit, title):
        """Plot Bloch sphere representation."""
        x, y, z = get_bloch_coordinates(state, qubit)

        # Draw sphere
        u = np.linspace(0, 2 * np.pi, 30)
        v = np.linspace(0, np.pi, 30)
        sphere_x = np.outer(np.cos(u), np.sin(v))
        sphere_y = np.outer(np.sin(u), np.sin(v))
        sphere_z = np.outer(np.ones(np.size(u)), np.cos(v))

        self.ax_bloch.plot_surface(sphere_x, sphere_y, sphere_z,
                                   color='lightblue', alpha=0.15,
                                   rstride=3, cstride=3, edgecolor='none')

        # Draw axes
        self.ax_bloch.plot([-1, 1], [0, 0], [0, 0], 'k-', linewidth=1, alpha=0.5)
        self.ax_bloch.plot([0, 0], [-1, 1], [0, 0], 'k-', linewidth=1, alpha=0.5)
        self.ax_bloch.plot([0, 0], [0, 0], [-1, 1], 'k-', linewidth=1, alpha=0.5)

        # Draw state vector
        self.ax_bloch.quiver(0, 0, 0, x, y, z, color='red',
                            linewidth=3, arrow_length_ratio=0.1, pivot='tail')

        # Labels
        self.ax_bloch.set_xlabel('X')
        self.ax_bloch.set_ylabel('Y')
        self.ax_bloch.set_zlabel('Z')
        self.ax_bloch.set_title(f'{title}\n({x:.2f}, {y:.2f}, {z:.2f})',
                               fontweight='bold', fontsize=10)

        self.ax_bloch.set_box_aspect([1, 1, 1])
        self.ax_bloch.set_xlim([-1, 1])
        self.ax_bloch.set_ylim([-1, 1])
        self.ax_bloch.set_zlim([-1, 1])

        # Remove panes for cleaner look
        self.ax_bloch.xaxis.pane.fill = False
        self.ax_bloch.yaxis.pane.fill = False
        self.ax_bloch.zaxis.pane.fill = False

    def _update_info_text(self, result):
        """Update the info text area."""
        if result is None:
            return

        if result["algorithm"] == "bell":
            text = "Bell State: Maximally entangled\n(|00> + |11>)/√2"
        elif result["algorithm"] == "ghz":
            text = f"GHZ State: {self.n_qubits}-qubit entanglement\nEqual superposition"
        elif result["algorithm"] == "grover":
            target_prob = result.get("target_probability", 0)
            text = f"Grover Search\nTarget: |{format(self.target, f'0{self.n_qubits}b')}>\n"
            text += f"Probability: {target_prob:.1%}\n"
            text += f"Random baseline: {1/2**self.n_qubits:.1%}"
        elif result["algorithm"] == "vqe":
            energy = result.get("energy", 0)
            ref = result.get("reference_energy", 0)
            error = abs(energy - ref)
            text = f"VQE - {self.molecule}\nEnergy: {energy:.4f} Ha\n"
            text += f"Reference: {ref:.4f} Ha\nError: {error:.4f} Ha"
        else:
            text = ""

        self.info_text.set_text(text)

    def _show_error(self, message):
        """Display error message."""
        self.ax_main.clear()
        self.ax_main.text(0.5, 0.5, f"Error:\n{message}",
                         ha='center', va='center', fontsize=12,
                         color='red', transform=self.ax_main.transAxes,
                         bbox=dict(boxstyle='round', facecolor='#FFE5E5'))

    def _export_results(self):
        """Export current results to files."""
        import json
        from datetime import datetime

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = "outputs"

        try:
            os.makedirs(output_dir, exist_ok=True)

            # Save JSON
            json_path = os.path.join(output_dir,
                                    f"{self.algorithm}_widget_{timestamp}.json")

            # Convert for JSON serialization
            export_data = {}
            for k, v in self.last_result.items():
                if isinstance(v, np.ndarray):
                    export_data[k] = v.tolist()
                elif isinstance(v, StateVector):
                    export_data[f"{k}_probs"] = v.probabilities().tolist()
                elif not callable(v):
                    export_data[k] = v

            with open(json_path, 'w') as f:
                json.dump(export_data, f, indent=2)

            # Save plot
            plot_path = os.path.join(output_dir,
                                    f"{self.algorithm}_widget_{timestamp}.png")
            self.fig.savefig(plot_path, dpi=150, bbox_inches='tight')

            # Update info text
            current_text = self.info_text.get_text()
            self.info_text.set_text(f"{current_text}\n\n✓ Exported to:\n{json_path}")

            self.fig.canvas.draw_idle()

        except Exception as e:
            self.info_text.set_text(f"Export failed:\n{str(e)}")
            self.fig.canvas.draw_idle()

    def show(self):
        """Display the interactive dashboard."""
        plt.show()

    def close(self):
        """Close the dashboard."""
        plt.close(self.fig)


# ==============================================================================
# CONVENIENCE FUNCTIONS
# ==============================================================================

def run_notebook_demo(figsize=(14, 9)):
    """
    Launch the interactive widget dashboard.

    This is the main entry point for using the dashboard in a notebook
    or code interpreter session.

    Usage:
        # In a Jupyter notebook (for interactive plots):
        %matplotlib widget
        from src.dashboard_widgets import run_notebook_demo
        run_notebook_demo()

        # Or for static inline plots:
        from src.dashboard_widgets import run_notebook_demo
        run_notebook_demo()

    Args:
        figsize: Figure size as (width, height) in inches

    Returns:
        WidgetDashboard instance
    """
    # Check if running in Jupyter
    try:
        from IPython import get_ipython
        ipython = get_ipython()
        if ipython is not None and 'IPKernelApp' in ipython.config:
            print("📊 Launching Quantum Dashboard in Jupyter mode...")
            print("💡 Tip: Use '%matplotlib widget' for interactive controls")
    except:
        print("📊 Launching Quantum Dashboard...")

    dash = WidgetDashboard(figsize=figsize)
    dash.show()

    return dash


def run_simple_dashboard(algorithm="bell", **params):
    """
    Run a single simulation and display results.

    Simpler alternative to the full widget dashboard.

    Args:
        algorithm: 'bell', 'ghz', 'grover', or 'vqe'
        **params: Algorithm parameters (n_qubits, target, molecule, etc.)

    Returns:
        Result dictionary
    """
    # Default parameters
    defaults = {
        "n_qubits": 2,
        "target": 0,
        "molecule": "H2",
        "depth": 3,
        "shots": 1024,
        "noise": 0.0
    }
    defaults.update(params)

    # Run simulation
    dash = WidgetDashboard()
    dash.algorithm = algorithm
    dash.n_qubits = defaults["n_qubits"]
    dash.target = defaults["target"]
    dash.molecule = defaults["molecule"]
    dash.depth = defaults["depth"]
    dash.shots = defaults["shots"]
    dash.noise = defaults["noise"]

    dash._run_simulation()
    dash.fig.suptitle(f'Quantum Simulator - {algorithm.upper()}',
                     fontsize=16, fontweight='bold')

    dash.show()
    return dash.last_result


def quick_bell():
    """Quick demo: Show Bell state."""
    return run_simple_dashboard("bell")


def quick_grover(n_qubits=3, target=5):
    """Quick demo: Show Grover search."""
    return run_simple_dashboard("grover", n_qubits=n_qubits, target=target)


def quick_vqe(molecule="H2", depth=3):
    """Quick demo: Show VQE simulation."""
    return run_simple_dashboard("vqe", molecule=molecule, depth=depth)


def quick_ghz(n_qubits=3):
    """Quick demo: Show GHZ state."""
    return run_simple_dashboard("ghz", n_qubits=n_qubits)


# ==============================================================================
# COMMAND LINE INTERFACE
# ==============================================================================

def main():
    """Entry point for command line usage."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Interactive Quantum Dashboard"
    )
    parser.add_argument("--algorithm", "-a", choices=["bell", "ghz", "grover", "vqe"],
                       default="bell", help="Initial algorithm")
    parser.add_argument("--qubits", "-q", type=int, default=2,
                       help="Number of qubits")
    parser.add_argument("--target", "-t", type=int, default=0,
                       help="Target for Grover")
    parser.add_argument("--molecule", "-m", default="H2",
                       choices=["H2", "H2_stretched", "caffeine_proxy"],
                       help="Molecule for VQE")
    parser.add_argument("--depth", "-d", type=int, default=3,
                       help="Circuit depth for VQE")

    args = parser.parse_args()

    dash = run_notebook_demo()
    dash.algorithm = args.algorithm
    dash.n_qubits = args.qubits
    dash.target = args.target
    dash.molecule = args.molecule
    dash.depth = args.depth
    dash._update_widget_visibility()
    dash._run_simulation()

    return dash


if __name__ == "__main__":
    main()
