import tkinter as tk
from tkinter import messagebox
import sympy as sp
from methods import bisection, modified_secant, seidel, linear_regression, lagrange_interpolation

BG, CARD, FG, ACC = "#0f172a", "#1e293b", "#f8fafc", "#a855f7"
FUNC_ERR = "Please check your inputs (e.g., Function: x**3 - x - 2)."
GENERIC = {
    "bisection": FUNC_ERR,
    "mod_secant": FUNC_ERR,
    "gauss": "Please check matrix, vector, and iterations inputs.",
    "regression": "Please enter valid comma-separated numbers.",
    "lagrange": "Please enter valid comma-separated numbers."
}


class Bad(Exception):
    pass


def read(widget):
    return widget.get("1.0", tk.END).strip() if isinstance(widget, tk.Text) else widget.get().strip()


def nums(text):
    return [float(v) for v in text.replace(",", " ").split()]


def as_func(text):
    x = sp.symbols("x")
    return sp.lambdify(x, sp.sympify(text), "math")


def rel(true, approx):
    return abs((true - approx) / true) * 100 if true != 0 else abs(true - approx) * 100


def run_bisection(e):
    it = int(read(e["iter"]))
    if it <= 0:
        raise Bad("Iterations must be positive.")

    root, exact, error, true_error, it = bisection(
        read(e["func"]), float(read(e["a"])), float(read(e["b"])), it
    )
    if root is None:
        raise Bad("Invalid interval: f(a) and f(b) must have opposite signs.")

    out = [f"Root: {root:.6f}", f"Iterations: {it}",
           "Approx Error: N/A" if error is None else f"Approx Error: {error:.4f}%"]
    if exact is not None:
        out.append(f"Exact Root: {exact} ({float(exact):.6f})")
        if true_error is not None:
            out.append(f"True Error: {true_error:.4f}%")
    return "\n".join(out)


def run_modified_secant(e):
    f = as_func(read(e["func"]))
    x0, delta, it = float(read(e["x0"])), float(read(e["delta"])), int(read(e["iter"]))
    if it <= 0 or delta == 0:
        raise Bad("Iterations must be positive and delta must not be zero.")

    result = modified_secant(f, x0, delta, it)
    if result is None:
        raise Bad("Division by zero encountered. Try a different initial guess.")

    root, actual, error, best, best_error = result
    out = [f"Root: {root:.6f}", f"Best Root: {best:.6f}",
           f"Iterations: {actual}", f"Approx Error: {error:.4f}%",
           f"Lowest Error: {best_error:.4f}%"]

    true_text = read(e["true"])
    if true_text:
        out.append(f"True Error: {rel(float(true_text), best):.4f}%")
    return "\n".join(out)


def run_gauss(e):
    rows = read(e["matrix_a"]).splitlines()
    A = [nums(row) for row in rows if row.strip()]
    b, it = nums(read(e["vector_b"])), int(read(e["iter"]))

    if not A or len(A) != len(b) or any(len(row) != len(b) for row in A) or it <= 0:
        raise Bad("Please check matrix, vector, and iterations inputs.")

    result = seidel(A, b, it)
    if result is None:
        raise Bad("Zero on the main diagonal (Division by zero).")

    solution, actual, error, is_exact = result
    out = ["Solution: " + ", ".join(
        f"x{i + 1} = {v:.6f}" for i, v in enumerate(solution)
    ), f"Iterations: {actual}", f"Approx Error: {error:.4f}%",
        "Result: Exact" if is_exact else "Result: Approximate"]

    true_text = read(e["true"])
    if true_text:
        true_values = nums(true_text)
        if len(true_values) != len(solution):
            raise Bad("True Values count must match number of variables.")
        out.append(f"True Error: {max(rel(t, v) for t, v in zip(true_values, solution)):.4f}%")
    is_dominant = all(abs(A[i][i]) > sum(abs(A[i][j]) for j in range(len(A)) if j != i) for i in range(len(A)))
    if not is_dominant:
        out.append("Warning: Matrix is not diagonally dominant (may diverge).")

    return "\n".join(out)


def run_regression(e):
    x, y = nums(read(e["x_vals"])), nums(read(e["y_vals"]))
    new_x = float(read(e["new_x"]))
    if len(x) != len(y) or not x:
        raise Bad("X and Y must have the same number of values.")

    result = linear_regression(x, y, new_x)
    if result is None:
        raise Bad("Denominator is zero (all X values are identical).")

    a0, a1, predicted = result
    sign = "+" if a1 >= 0 else "-"
    return "\n".join([
        f"Regression Line: y = {a0:.4f} {sign} {abs(a1):.4f}x",
        f"Intercept: {a0:.4f}", f"Slope: {a1:.4f}",
        f"Predicted Y: {predicted:.6f}"
    ])


def run_lagrange(e):
    x, y = nums(read(e["x_vals"])), nums(read(e["y_vals"]))
    value = float(read(e["target_x"]))
    if len(x) != len(y) or not x:
        raise Bad("X and Y must have the same number of values.")
    if len(set(x)) != len(x):
        raise Bad("X values must be different.")

    answer = lagrange_interpolation(x, y, value)
    return f"Interpolated Value at X = {value}: {answer:.6f}"


SCREENS = [
    ("bisection", "Bisection", "Bisection Calculator", "Calculate Root", run_bisection,
     [("func", "Function (e.g., x**3 - x - 2):", 0), ("a", "Lower Bound (a):", 0),
      ("b", "Upper Bound (b):", 0), ("iter", "Iterations (e.g., 10):", 0)]),
    ("mod_secant", "Modified Secant", "Modified Secant Calculator", "Calculate Root", run_modified_secant,
     [("func", "Function (e.g., x**3 - x - 2):", 0), ("x0", "Initial Guess (x0):", 0),
      ("delta", "Delta (e.g., 0.01):", 0), ("iter", "Iterations (e.g., 10):", 0),
      ("true", "True Value (Optional):", 0)]),
    ("gauss", "Gauss-Seidel", "Gauss-Seidel Calculator", "Calculate Solution", run_gauss,
     [("matrix_a", "Matrix A (rows on new lines):", 1), ("vector_b", "Vector b:", 0),
      ("iter", "Iterations (e.g., 10):", 0), ("true", "True Values (Optional):", 0)]),
    ("regression", "Linear Regression", "Linear Regression Calculator", "Calculate Line & Predict",
     run_regression,
     [("x_vals", "X Values (e.g., 1, 2, 3):", 0), ("y_vals", "Y Values (e.g., 2, 4, 6):", 0),
      ("new_x", "Expected X (Predict Y):", 0)]),
    ("lagrange", "Lagrange Interpolation", "Lagrange Interpolation", "Calculate Value", run_lagrange,
     [("x_vals", "X Values (e.g., 1, 2, 4):", 0), ("y_vals", "Y Values (e.g., 1, 4, 16):", 0),
      ("target_x", "Value of X to Interpolate:", 0)])
]


def show(out, run, entries, key):
    try:
        out.config(text=run(entries))
    except Bad as error:
        messagebox.showerror("Error", str(error))
    except Exception:
        messagebox.showerror("Error", GENERIC[key])


def build_page(area, screen):
    key, name, title, button, run, fields = screen
    page = tk.Frame(area, bg=BG)
    tk.Label(page, text=title, bg=BG, fg=ACC,
             font=("Helvetica", 18, "bold")).pack(pady=25)

    form = tk.Frame(page, bg=BG)
    form.pack(pady=10, padx=35, fill="x")
    form.columnconfigure(1, weight=1)
    entries = {}

    for i, (k, label, multi) in enumerate(fields):
        tk.Label(form, text=label, bg=BG, fg=FG,
                 font=("Helvetica", 11)).grid(row=i, column=0, sticky="nw" if multi else "w", pady=8, padx=6)
        widget = (tk.Text(form, height=3, bg=CARD, fg=FG, insertbackground=FG,
                          font=("Helvetica", 12)) if multi else
                  tk.Entry(form, bg=CARD, fg=FG, insertbackground=FG, font=("Helvetica", 12)))
        widget.grid(row=i, column=1, pady=8, padx=6, sticky="ew")
        entries[k] = widget

    output = tk.Label(page, text="Results will appear here...", bg=CARD, fg=ACC,
                      justify="left", anchor="w", padx=20, pady=20,
                      borderwidth=1, relief="ridge", font=("Helvetica", 11, "bold"))
    tk.Button(page, text=button, bg=ACC, fg="white", borderwidth=0, cursor="hand2",
              font=("Helvetica", 12, "bold"),
              command=lambda: show(output, run, entries, key)).pack(pady=20, ipadx=25, ipady=8)
    output.pack(fill="x", padx=40)
    return page


def main():
    root = tk.Tk()
    root.title("Numerical Methods Calculator")
    root.geometry("760x660")
    root.configure(bg=BG)

    side = tk.Frame(root, bg=CARD, width=210)
    side.pack(side="left", fill="y")
    side.pack_propagate(False)
    tk.Frame(root, bg="#334155", width=1).pack(side="left", fill="y")

    area = tk.Frame(root, bg=BG)
    area.pack(side="right", fill="both", expand=True)
    tk.Label(side, text="Math 3\nMethods", bg=CARD, fg=ACC,
             font=("Helvetica", 18, "bold")).pack(pady=30)

    pages = {s[0]: build_page(area, s) for s in SCREENS}
    buttons = {}

    def go(key):
        for page in pages.values():
            page.place_forget()
        pages[key].place(relwidth=1, relheight=1)
        for name, button in buttons.items():
            selected = name == key
            button.config(bg=ACC if selected else CARD, fg="white" if selected else FG,
                          font=("Helvetica", 11, "bold") if selected else ("Helvetica", 11))

    for screen in SCREENS:
        button = tk.Button(side, text=screen[1], bg=CARD, fg=FG, borderwidth=0,
                           cursor="hand2", font=("Helvetica", 11),
                           command=lambda key=screen[0]: go(key))
        button.pack(fill="x", pady=4, ipady=10)
        buttons[screen[0]] = button

    go(SCREENS[0][0])
    root.mainloop()


if __name__ == "__main__":
    main()
