import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from sympy import Symbol
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from calc_engine import CalculatorError


def nacrtaj_funkciju(
    funkcija_str: str,
    x_min: float = -10.0,
    x_max: float = 10.0,
    broj_tacaka: int = 1000,
) -> None:
    """Parsira funkciju po 'x' i crta njen grafik na intervalu [x_min, x_max]."""
    if not funkcija_str or not funkcija_str.strip():
        raise CalculatorError("Funkcija ne može biti prazna.")

    if x_min >= x_max:
        raise CalculatorError("x_min mora biti manje od x_max.")

    if broj_tacaka < 10:
        raise CalculatorError("Broj tačaka mora biti najmanje 10.")

    tekst = funkcija_str.strip()
    if "=" in tekst:
        leva, desna = tekst.split("=", 1)
        if leva.strip().lower() in {"f(x)", "y"}:
            tekst = desna.strip()
        else:
            raise CalculatorError("Za crtanje unesi samo izraz po x (npr. x^2 - 4).")

    transformations = standard_transformations + (
        implicit_multiplication_application,
        convert_xor,
    )
    x = Symbol("x", real=True)
    local_dict = {
        "x": x,
        "sqrt": sp.sqrt,
        "cbrt": lambda v: sp.real_root(v, 3),
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "log": sp.log,
        "ln": lambda v: sp.log(v),
        "exp": sp.exp,
        "abs": sp.Abs,
        "pi": sp.pi,
        "e": sp.E,
    }

    try:
        expr = parse_expr(tekst, local_dict=local_dict, transformations=transformations)
    except Exception as exc:
        raise CalculatorError(f"Neispravna funkcija: '{funkcija_str}'") from exc

    visak = {str(s) for s in expr.free_symbols if str(s) != "x"}
    if visak:
        raise CalculatorError(f"Dozvoljena je samo promenljiva 'x' (višak: {', '.join(sorted(visak))}).")

    f_num = sp.lambdify(x, expr, modules=["numpy"])

    x_vrednosti = np.linspace(x_min, x_max, broj_tacaka)
    with np.errstate(all="ignore"):
        y_vrednosti = np.array(f_num(x_vrednosti), dtype=np.complex128)

    # Zadržavamo samo realne vrednosti; kompleksne i NaN/inf pretvaramo u NaN da se ne crtaju pogrešno
    stvarni_deo = np.real(y_vrednosti)
    kompleksni_deo = np.imag(y_vrednosti)
    nevalidno = (~np.isfinite(stvarni_deo)) | (~np.isfinite(kompleksni_deo)) | (np.abs(kompleksni_deo) > 1e-9)

    y_cisto = np.where(nevalidno, np.nan, stvarni_deo)

    # Prekidamo liniju kod velikih skokova (npr. asimptote kod tan(x) ili 1/x)
    if len(y_cisto) > 2:
        razlike = np.abs(np.diff(y_cisto))
        skokovi = np.where(razlike > 50)[0]
        for idx in skokovi:
            y_cisto[idx + 1] = np.nan

    plt.figure(figsize=(8, 5))
    plt.plot(x_vrednosti, y_cisto, linewidth=2, label=f"f(x) = {tekst}")
    plt.axhline(0, linewidth=0.9, color="black")
    plt.axvline(0, linewidth=0.9, color="black")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.title(f"Grafik funkcije f(x) = {tekst}")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.legend()
    plt.tight_layout()
    plt.show()