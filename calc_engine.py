import sympy as sp

from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)
from sympy import Eq, solve, Symbol
class CalculatorError(ValueError):
    """Greška prilikom parsiranja ili računanja matematičkog izraza."""


def izracunaj_izraz(izraz: str) -> float:
    """Izračunava numeričku vrednost matematičkog izraza u realnom domenu."""
    if not izraz or not izraz.strip():
        raise CalculatorError("Izraz ne može biti prazan.")

    transformations = standard_transformations + (
        implicit_multiplication_application, #omogućava zapise tipa 2x ili 3(4+1) umesto da  *
        convert_xor, # cita ^ kao **
    )

    local_dict = {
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
        expr = parse_expr(
            izraz.strip(),
            local_dict=local_dict,
            transformations=transformations,
            evaluate=True,
        )
    except Exception as exc:
        raise CalculatorError(f"Neispravan izraz: '{izraz}'") from exc

    if expr.free_symbols:
        simboli = ", ".join(sorted(str(s) for s in expr.free_symbols))
        raise CalculatorError(f"Nepodržane promenljive u izrazu: {simboli}")

    rezultat = expr.evalf()

    if rezultat.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
        raise CalculatorError("Matematički nedefinisan rezultat (npr. deljenje nulom).")

    if not rezultat.is_real:
        raise CalculatorError("Rezultat nije realan broj (npr. koren negativnog broja).")

    return float(rezultat)


def resi_jednacinu(jednacina_str: str) -> list[float]:
    """Rešava jednačinu po promenljivoj 'x' i vraća realna rešenja."""
    if not jednacina_str or not jednacina_str.strip():
        raise CalculatorError("Jednačina ne može biti prazna.")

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

    tekst = jednacina_str.strip()
    try:
        if "=" in tekst:
            delovi = tekst.split("=")
            if len(delovi) != 2:
                raise CalculatorError("Jednačina može imati samo jedan znak '='.")
            leva = parse_expr(delovi[0], local_dict=local_dict, transformations=transformations)
            desna = parse_expr(delovi[1], local_dict=local_dict, transformations=transformations)
            eq = Eq(leva, desna)
        else:
            izraz = parse_expr(tekst, local_dict=local_dict, transformations=transformations)
            eq = Eq(izraz, 0)
    except CalculatorError:
        raise
    except Exception as exc:
        raise CalculatorError(f"Neispravna jednačina: '{jednacina_str}'") from exc

    # Provera da li postoje druge promenljive osim x
    visak = {str(s) for s in eq.free_symbols if str(s) != "x"}
    if visak:
        raise CalculatorError(f"Dozvoljena je samo promenljiva 'x' (višak: {', '.join(sorted(visak))}).")

    resenja = solve(eq, x)
    realna_resenja: list[float] = []

    for r in resenja:
        vrednost = r.evalf()
        if vrednost.is_real and not vrednost.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
            realna_resenja.append(round(float(vrednost), 10))

    return realna_resenja


if __name__ == "__main__":
    from plotter import nacrtaj_funkciju
    from tok_funkcije import ispisi_tok_funkcije

    print("Kalkulator je spreman. Ukucaj izraz (ili 'exit' za izlaz).")
    while True:
        unos = input("\nIzraz > ").strip()
        if unos.lower() in {"exit", "quit", "q"}:
            print("Ćao!")
            break
        if not unos:
            continue
        if "=" in unos:
            try:
                res = resi_jednacinu(unos)
                print(f"x = {res}" if res else "Nema realnih rešenja.")
            except CalculatorError as err:
                print(f"Greška: {err}")
            continue

        if unos.lower().startswith("plot "):
            funkcija = unos[5:].strip()
            try:
                nacrtaj_funkciju(funkcija)
            except CalculatorError as err:
                print(f"Greška: {err}")
            continue

        if unos.lower().startswith("tok "):
            funkcija = unos[4:].strip()
            try:
                ispisi_tok_funkcije(funkcija)
            except CalculatorError as err:
                print(f"Greška: {err}")
            continue

        try:
            rez = izracunaj_izraz(unos)
            print(f"= {rez}")
        except CalculatorError as err:
            print(f"Greška: {err}")