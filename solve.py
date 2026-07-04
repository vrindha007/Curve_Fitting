import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize


def parametric_curve(theta_deg, M, X, t):

    t = np.asarray(t, dtype=float)
    theta = np.radians(theta_deg)
    exp_term = np.exp(M * np.abs(t))
    x = (
        t * np.cos(theta)
        - exp_term * np.sin(0.3 * t) * np.sin(theta)
        + X
    )
    y = (
        42
        + t * np.sin(theta)
        + exp_term * np.sin(0.3 * t) * np.cos(theta)
    )
    return x, y


def total_loss(params, x_data, y_data):
    
    theta_deg, M, X = params

    t = np.linspace(6, 60, 5000)
    x_curve, y_curve = parametric_curve(theta_deg, M, X, t)

    dx = x_data[:, None] - x_curve[None, :]
    dy = y_data[:, None] - y_curve[None, :]

    dist2 = dx**2 + dy**2
    min_dist2 = np.min(dist2, axis=1)

    return np.mean(min_dist2)


def total_l1_loss(params, x_data, y_data):
    
    theta_deg, M, X = params

    t = np.linspace(6, 60, 5000)
    x_curve, y_curve = parametric_curve(theta_deg, M, X, t)

    dx = np.abs(x_data[:, None] - x_curve[None, :])
    dy = np.abs(y_data[:, None] - y_curve[None, :])

    l1 = dx + dy
    return np.mean(np.min(l1, axis=1))


def main():
    df = pd.read_csv("xy_data.csv")
    x_data = df["x"].values
    y_data = df["y"].values

    initial_guesses = [
        [5, -0.03, 10],
        [10, 0.04, 90],
        [25, 0.00, 50],
        [45, -0.02, 80],
        [35, 0.03, 20],
    ]

    bounds = [
        (0, 50),        
        (-0.05, 0.05), 
        (0, 100),      
    ]

    best_result = None
    for guess in initial_guesses:
        result = minimize(
            total_loss,
            x0=guess,
            args=(x_data, y_data),
            method="L-BFGS-B",
            bounds=bounds,
        )
        print(f"Initial guess: {guess}")
        print(f"Final params : theta={result.x[0]:.6f}, "
              f"M={result.x[1]:.6f}, X={result.x[2]:.6f}")
        print(f"Final loss   : {result.fun:.8e}")
        print("-" * 50)

        if best_result is None or result.fun < best_result.fun:
            best_result = result

    print("\nBEST OVERALL PARAMS:", best_result.x)
    print("Best loss (squared):", best_result.fun)

    l1 = total_l1_loss(best_result.x, x_data, y_data)
    print("Mean L1 loss at best params:", l1)

    theta_fit, M_fit, X_fit = best_result.x
    t = np.linspace(6, 60, 5000)
    x_fit, y_fit = parametric_curve(theta_fit, M_fit, X_fit, t)

    plt.figure(figsize=(8, 6))
    plt.scatter(x_data, y_data, s=8, c="red", label="Data")
    plt.plot(x_fit, y_fit, "b", lw=2, label="Fitted Curve")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.title("Measured Data vs Fitted Parametric Model")
    plt.savefig("fit_result.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()