import numpy as np
import matplotlib.pyplot as plt
import os

class ContinuousSignal:
    def __init__(self, func):
        self.func = func


    def shift(self, t_shift):
        def shifted_func(t):
            return self.func(t - t_shift)
        return ContinuousSignal(shifted_func)


    def add(self, other):
        def added_func(t):
            return self.func(t) + other.func(t)
        return ContinuousSignal(added_func)


    def multiply(self, other):
        def multiplied_func(t):
            return self.func(t) * other.func(t)
        return ContinuousSignal(multiplied_func)


    def multiply_const_factor(self, scalar):
        def scaled_func(t):
            return scalar * self.func(t)
        return ContinuousSignal(scaled_func)


    def plot(self, t_min, t_max, num_points=500, title="Continuous Signal", ax=None):
        t = np.linspace(t_min, t_max, num_points)
        y = self.func(t)
        if ax is None:
            plt.figure(figsize=(8, 4))
            plt.plot(t, y)
            plt.title(title)
            plt.xlabel("t (Time)")
            plt.ylabel("x(t)")
            plt.grid(True)
        else:
            ax.plot(t, y)
            ax.set_title(title)
            ax.grid(True)


class LTI_Continuous:
    def __init__(self, impulse_response):
        self.h = impulse_response


    def linear_combination_of_impulses(self, input_signal, delta, t_range):
        impulses = []
        coeffs = []
        
        def base_rect(t):
            return np.where((t >= 0) & (t < delta), 1.0/delta, 0.0)
        
        t_min, t_max = t_range
        
        tk_values = np.arange(t_min, t_max, delta)
        
        for tk in tk_values:
            
            ck = input_signal.func(tk) * delta
            
            # Shifted impulse: delta_delta(t - tk) [cite: 35, 38]
            shifted_pulse = ContinuousSignal(lambda t, tk_val=tk: base_rect(t - tk_val))
            
            impulses.append(shifted_pulse)
            coeffs.append(ck)
            
        return impulses, coeffs

    def output_approx(self, input_signal, delta):
        raise NotImplementedError("Not required for this practice.")

def main():
    
    output_dir = "continuous_practice"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    
    def unit_step(t):
        return np.where(t >= 0, 1.0, 0.0)
    
    
    def input_func(t):
        return np.exp(-t) * unit_step(t)
    
    T = 3
    x = ContinuousSignal(input_func)
    h = ContinuousSignal(unit_step)
    system = LTI_Continuous(h)

    # Figure 1: Input Signal [cite: 56]
    plt.figure(figsize=(8, 4))
    x.plot(-T, T, title=f"Figure 1: Input Signal x(t), INF={T}")
    plt.savefig(f"{output_dir}/figure1_input.png")
    plt.close()

    # Figure 2: Reconstruction and Grid [cite: 73, 74]
    delta_val = 0.5
    imps, cks = system.linear_combination_of_impulses(x, delta_val, (-T, T))
    
    def reconstructed_func(t):
        # x_hat(t) = sum of c_k * impulse_k(t) [cite: 52, 53]
        total = 0
        for c, imp in zip(cks, imps):
            total += c * imp.func(t)
        return total

    # Plot grid (truncated for brevity, same logic as discrete plot)
    fig, axes = plt.subplots(4, 3, figsize=(15, 12))
    axes = axes.flatten()
    for i in range(min(11, len(cks))):
        # Component x_k(t) = c_k * delta_delta(t - t_k) [cite: 74]
        def comp_func(t, coeff=cks[i], pulse=imps[i]):
            return coeff * pulse.func(t)
        ContinuousSignal(comp_func).plot(-T, T, ax=axes[i], title=f"Component {i}")
    
    ContinuousSignal(reconstructed_func).plot(-T, T, ax=axes[11], title="Reconstructed Signal [cite: 74]")
    plt.savefig(f"{output_dir}/figure2_grid.png")
    plt.close()

    # Figure 3: Varying Delta [cite: 75, 77]
    deltas = [0.5, 0.1, 0.05, 0.01]
    fig3, axes3 = plt.subplots(2, 2, figsize=(12, 10))
    axes3 = axes3.flatten()

    for i, d in enumerate(deltas):
        cur_imps, cur_cks = system.linear_combination_of_impulses(x, d, (-T, T))
        
        def rec_overlay(t, cs=cur_cks, ms=cur_imps):
            res = 0
            for c_val, m_val in zip(cs, ms):
                res += c_val * m_val.func(t)
            return res
        
        t_vals = np.linspace(-T, T, 500)
        axes3[i].plot(t_vals, x.func(t_vals), label="x(t) [cite: 77]")
        axes3[i].plot(t_vals, rec_overlay(t_vals), '--', label=f"Reconstructed ($\Delta={d}$)")
        axes3[i].set_title(f"$\Delta = {d}$")
        axes3[i].legend()

    plt.savefig(f"{output_dir}/figure3_varying_delta.png")
    plt.show()

if __name__ == "__main__":
    main()

