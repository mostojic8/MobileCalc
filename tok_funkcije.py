import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from sympy import Symbol, diff, limit, oo, simplify, solveset
from sympy.calculus.util import continuous_domain
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from calc_engine import CalculatorError


def parsiraj_funkciju(funkcija_str: str) -> tuple[sp.Expr, Symbol]:
    """Pretvara tekst funkcije po 'x' u SymPy izraz."""
    if not funkcija_str or not funkcija_str.strip():
        raise CalculatorError("Funkcija ne može biti prazna.")

    tekst = funkcija_str.strip()
    if "=" in tekst:
        leva, desna = tekst.split("=", 1)
        if leva.strip().lower() in {"f(x)", "y"}:
            tekst = desna.strip()
        else:
            raise CalculatorError("Unesi funkciju u obliku npr. 'x^3 - 3*x' ili 'f(x) = x^2 - 4'.")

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

    return expr, x


def ispisi_tok_funkcije(funkcija_str: str, x_min: float = -10.0, x_max: float = 10.0) -> None:
    """Ispituje kompletan tok funkcije i na kraju crta grafik sa bitnim tačkama."""
    expr, x = parsiraj_funkciju(funkcija_str)
    reals = sp.S.Reals

    print(f"\n================ TOK FUNKCIJE: f(x) = {expr} ================")

    # 1. Domen
    domen = continuous_domain(expr, x, reals)
    print(f"1. Domen: {domen}")

    # 2. Parnost / neparnost
    f_minus_x = simplify(expr.subs(x, -x))
    if simplify(f_minus_x - expr) == 0:
        parnost = "Parna funkcija (f(-x) = f(x))"
    elif simplify(f_minus_x + expr) == 0:
        parnost = "Neparna funkcija (f(-x) = -f(x))"
    else:
        parnost = "Ni parna ni neparna"
    print(f"2. Parnost: {parnost}")

    # 3. Nule i presek sa y-osom
    nule_skup = solveset(expr, x, domain=reals)
    nule = list(nule_skup) if isinstance(nule_skup, sp.FiniteSet) else []
    print(f"3. Nule (f(x) = 0): {nule_skup}")
    if 0 in domen:
        y_presek = simplify(expr.subs(x, 0))
        print(f"   Presek sa y-osom: (0, {y_presek})")
    else:
        print("   Presek sa y-osom: Nema (0 nije u domenu)")

    # 4. Znak funkcije
    pozitivna = solveset(expr > 0, x, domain=reals)
    negativna = solveset(expr < 0, x, domain=reals)
    print(f"4. Znak funkcije:")
    print(f"   f(x) > 0 za x ∈ {pozitivna}")
    print(f"   f(x) < 0 za x ∈ {negativna}")

    # 5. Asimptote (limesi)
    print("5. Asimptote:")
    # Vertikalne (tražimo tačke prekida unutar R)
    prekidi = sp.Complement(reals, domen)
    vertikalne = []
    if isinstance(prekidi, sp.FiniteSet):
        for p in prekidi:
            l_levo = limit(expr, x, p, dir="-")
            l_desno = limit(expr, x, p, dir="+")
            if l_levo in (oo, -oo) or l_desno in (oo, -oo):
                vertikalne.append(p)
    print(f"   Vertikalne: {[f'x = {v}' for v in vertikalne] if vertikalne else 'Nema'}")

    # Horizontalne i kose
    lim_plus = limit(expr, x, oo)
    lim_minus = limit(expr, x, -oo)
    horiz = []
    if lim_plus.is_real:
        horiz.append(f"y = {lim_plus} (za x -> +∞)")
    if lim_minus.is_real:
        horiz.append(f"y = {lim_minus} (za x -> -∞)")
    print(f"   Horizontalne: {horiz if horiz else 'Nema'}")

    kose = []
    for smer, oznaka in [(oo, "+∞"), (-oo, "-∞")]:
        lim_smer = lim_plus if smer == oo else lim_minus
        if not lim_smer.is_real:
            k = limit(expr / x, x, smer)
            if k.is_real and k != 0:
                n = limit(expr - k * x, x, smer)
                if n.is_real:
                    kose.append(f"y = {simplify(k * x + n)} (za x -> {oznaka})")
    print(f"   Kose: {kose if kose else 'Nema'}")

    # 6. Prvi izvod i monotonost
    prvi_izvod = simplify(diff(expr, x))
    rast = solveset(prvi_izvod > 0, x, domain=reals)
    opadanje = solveset(prvi_izvod < 0, x, domain=reals)
    print(f"6. Prvi izvod: f'(x) = {prvi_izvod}")
    print(f"   Raste (f'(x) > 0): {rast}")
    print(f"   Opada (f'(x) < 0): {opadanje}")

    # 7. Ekstremne vrednosti
    stacionarne_skup = solveset(prvi_izvod, x, domain=reals)
    drugi_izvod = simplify(diff(prvi_izvod, x))
    ekstremi = []
    if isinstance(stacionarne_skup, sp.FiniteSet):
        for x0 in stacionarne_skup:
            if x0 in domen:
                y0 = simplify(expr.subs(x, x0))
                d2 = drugi_izvod.subs(x, x0)
                if d2.is_real and d2 > 0:
                    ekstremi.append(("Minimum", x0, y0))
                elif d2.is_real and d2 < 0:
                    ekstremi.append(("Maksimum", x0, y0))
    print("7. Ekstremne vrednosti:")
    if ekstremi:
        for tip, x0, y0 in ekstremi:
            print(f"   {tip}: ({x0}, {y0})")
    else:
        print("   Nema (ili je potreban viši izvod)")

    # 8. Drugi izvod, konveksnost/konkavnost i prevojne tačke
    konveksna = solveset(drugi_izvod > 0, x, domain=reals)
    konkavna = solveset(drugi_izvod < 0, x, domain=reals)
    kandidati_prevoj = solveset(drugi_izvod, x, domain=reals)
    prevojne = []
    if isinstance(kandidati_prevoj, sp.FiniteSet):
        treci_izvod = diff(drugi_izvod, x)
        for xp in kandidati_prevoj:
            if xp in domen and treci_izvod.subs(x, xp) != 0:
                prevojne.append((xp, simplify(expr.subs(x, xp))))
    print(f"8. Drugi izvod: f''(x) = {drugi_izvod}")
    print(f"   Konveksna (f''(x) > 0): {konveksna}")
    print(f"   Konkavna  (f''(x) < 0): {konkavna}")
    print(f"   Prevojne tačke: {prevojne if prevojne else 'Nema'}")
    print("==============================================================\n")

    # 9. Grafik sa obeleženim nulama, ekstremima i prevojnim tačkama
    _nacrtaj_tok_grafik(expr, x, nule, ekstremi, prevojne, vertikalne, x_min, x_max)


def _nacrtaj_tok_grafik(expr, x, nule, ekstremi, prevojne, vertikalne, x_min, x_max):
    f_num = sp.lambdify(x, expr, modules=["numpy"])
    xs = np.linspace(x_min, x_max, 1200)
    with np.errstate(all="ignore"):
        ys = np.array(f_num(xs), dtype=np.complex128)

    real_y = np.real(ys)
    imag_y = np.imag(ys)
    bad = (~np.isfinite(real_y)) | (~np.isfinite(imag_y)) | (np.abs(imag_y) > 1e-9)
    y_clean = np.where(bad, np.nan, real_y)

    if len(y_clean) > 2:
        skokovi = np.where(np.abs(np.diff(y_clean)) > 50)[0]
        for idx in skokovi:
            y_clean[idx + 1] = np.nan

    plt.figure(figsize=(9, 6))
    plt.plot(xs, y_clean, linewidth=2, label=f"f(x) = {expr}")
    plt.axhline(0, color="black", linewidth=0.9)
    plt.axvline(0, color="black", linewidth=0.9)

    for v in vertikalne:
        if v.is_real:
            plt.axvline(float(v), color="gray", linestyle="--", linewidth=1, label=f"Asimptota x={v}")

    for n in nule:
        if n.is_real:
            plt.scatter([float(n)], [0], color="green", zorder=5, label=f"Nula ({n}, 0)")

    for tip, x0, y0 in ekstremi:
        if x0.is_real and y0.is_real:
            plt.scatter([float(x0)], [float(y0)], color="red", zorder=6, label=f"{tip} ({x0}, {y0})")

    for xp, yp in prevojne:
        if xp.is_real and yp.is_real:
            plt.scatter([float(xp)], [float(yp)], color="orange", zorder=6, label=f"Prevoj ({xp}, {yp})")

    plt.ylim(-15, 15)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.title(f"Tok funkcije f(x) = {expr}")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    unos = input("Unesi funkciju f(x) za kompletan tok: ")
    ispisi_tok_funkcije(unos)

def analiziraj_tok_za_web(funkcija_str: str, x_min: float = -10.0, x_max: float = 10.0) -> tuple[dict, plt.Figure]:
    """Vraća rečnik sa svim koracima toka funkcije i matplotlib figuru za web prikaz."""
    if x_min >= x_max:
        raise CalculatorError("x_min mora biti manje od x_max.")

    expr, x = parsiraj_funkciju(funkcija_str)
    reals = sp.S.Reals

    # 1. Domen
    domen = continuous_domain(expr, x, reals)

    # 2. Parnost
    f_minus_x = simplify(expr.subs(x, -x))
    if simplify(f_minus_x - expr) == 0:
        parnost = "Parna funkcija: f(-x) = f(x)"
    elif simplify(f_minus_x + expr) == 0:
        parnost = "Neparna funkcija: f(-x) = -f(x)"
    else:
        parnost = "Ni parna ni neparna"

    # 3. Nule i presek sa y-osom
    nule_skup = solveset(expr, x, domain=reals)
    nule = list(nule_skup) if isinstance(nule_skup, sp.FiniteSet) else []
    y_presek = f"(0, {simplify(expr.subs(x, 0))})" if 0 in domen else "Nema (0 nije u domenu)"

    # 4. Znak funkcije
    pozitivna = solveset(expr > 0, x, domain=reals)
    negativna = solveset(expr < 0, x, domain=reals)

    # 5. Asimptote
    prekidi = sp.Complement(reals, domen)
    vertikalne = []
    if isinstance(prekidi, sp.FiniteSet):
        for p in prekidi:
            if limit(expr, x, p, dir="-") in (oo, -oo) or limit(expr, x, p, dir="+") in (oo, -oo):
                vertikalne.append(p)

    lim_plus = limit(expr, x, oo)
    lim_minus = limit(expr, x, -oo)
    horiz = []
    if lim_plus.is_real:
        horiz.append(f"y = {lim_plus} (x → +∞)")
    if lim_minus.is_real:
        horiz.append(f"y = {lim_minus} (x → -∞)")

    kose = []
    for smer, oznaka in [(oo, "+∞"), (-oo, "-∞")]:
        lim_smer = lim_plus if smer == oo else lim_minus
        if not lim_smer.is_real:
            k = limit(expr / x, x, smer)
            if k.is_real and k != 0:
                n = limit(expr - k * x, x, smer)
                if n.is_real:
                    kose.append(f"y = {simplify(k * x + n)} (x → {oznaka})")

    # 6. Prvi izvod i monotonost
    prvi_izvod = simplify(diff(expr, x))
    rast = solveset(prvi_izvod > 0, x, domain=reals)
    opadanje = solveset(prvi_izvod < 0, x, domain=reals)

    # 7. Ekstremne vrednosti
    stacionarne_skup = solveset(prvi_izvod, x, domain=reals)
    drugi_izvod = simplify(diff(prvi_izvod, x))
    ekstremi = []
    if isinstance(stacionarne_skup, sp.FiniteSet):
        for x0 in stacionarne_skup:
            if x0 in domen:
                y0 = simplify(expr.subs(x, x0))
                d2 = drugi_izvod.subs(x, x0)
                if d2.is_real and d2 > 0:
                    ekstremi.append(("Minimum", x0, y0))
                elif d2.is_real and d2 < 0:
                    ekstremi.append(("Maksimum", x0, y0))

    # 8. Drugi izvod, konveksnost/konkavnost i prevojne tačke
    konveksna = solveset(drugi_izvod > 0, x, domain=reals)
    konkavna = solveset(drugi_izvod < 0, x, domain=reals)
    kandidati_prevoj = solveset(drugi_izvod, x, domain=reals)
    prevojne = []
    if isinstance(kandidati_prevoj, sp.FiniteSet):
        treci_izvod = diff(drugi_izvod, x)
        for xp in kandidati_prevoj:
            if xp in domen and treci_izvod.subs(x, xp) != 0:
                prevojne.append((xp, simplify(expr.subs(x, xp))))

    # 9. Grafik kao figura (bez plt.show())
    f_num = sp.lambdify(x, expr, modules=["numpy"])
    xs = np.linspace(x_min, x_max, 1200)
    with np.errstate(all="ignore"):
        ys = np.array(f_num(xs), dtype=np.complex128)

    real_y = np.real(ys)
    imag_y = np.imag(ys)
    bad = (~np.isfinite(real_y)) | (~np.isfinite(imag_y)) | (np.abs(imag_y) > 1e-9)
    y_clean = np.where(bad, np.nan, real_y)

    if len(y_clean) > 2:
        skokovi = np.where(np.abs(np.diff(y_clean)) > 50)[0]
        for idx in skokovi:
            y_clean[idx + 1] = np.nan

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(xs, y_clean, linewidth=2, label=f"f(x) = {expr}")
    ax.axhline(0, color="black", linewidth=0.9)
    ax.axvline(0, color="black", linewidth=0.9)

    for v in vertikalne:
        if v.is_real:
            ax.axvline(float(v), color="gray", linestyle="--", linewidth=1, label=f"Asimptota x={v}")
    for n in nule:
        if n.is_real:
            ax.scatter([float(n)], [0], color="green", zorder=5, label=f"Nula ({n}, 0)")
    for tip, x0, y0 in ekstremi:
        if x0.is_real and y0.is_real:
            ax.scatter([float(x0)], [float(y0)], color="red", zorder=6, label=f"{tip} ({x0}, {y0})")
    for xp, yp in prevojne:
        if xp.is_real and yp.is_real:
            ax.scatter([float(xp)], [float(yp)], color="orange", zorder=6, label=f"Prevoj ({xp}, {yp})")

    ax.set_ylim(-15, 15)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_title(f"Grafik funkcije f(x) = {expr}")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.legend()
    fig.tight_layout()

    rezultat = {
        "izraz": str(expr),
        "domen": str(domen),
        "parnost": parnost,
        "nule": str(nule_skup),
        "y_presek": y_presek,
        "pozitivna": str(pozitivna),
        "negativna": str(negativna),
        "vertikalne": [f"x = {v}" for v in vertikalne] if vertikalne else ["Nema"],
        "horizontalne": horiz if horiz else ["Nema"],
        "kose": kose if kose else ["Nema"],
        "prvi_izvod": str(prvi_izvod),
        "rast": str(rast),
        "opadanje": str(opadanje),
        "ekstremi": [f"{tip}: ({x0}, {y0})" for tip, x0, y0 in ekstremi] if ekstremi else ["Nema"],
        "drugi_izvod": str(drugi_izvod),
        "konveksna": str(konveksna),
        "konkavna": str(konkavna),
        "prevojne": [f"({xp}, {yp})" for xp, yp in prevojne] if prevojne else ["Nema"],
    }
    return rezultat, fig