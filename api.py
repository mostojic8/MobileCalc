import matplotlib

matplotlib.use("Agg")

import base64
import io
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import matplotlib.pyplot as plt
from pydantic import BaseModel

from calc_engine import CalculatorError, izracunaj_izraz, resi_jednacinu
from tok_funkcije import analiziraj_tok_za_web

app = FastAPI(title="FlutterCalc API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ExpressionRequest(BaseModel):
    expression: str


class EquationRequest(BaseModel):
    equation: str


class FunctionAnalysisRequest(BaseModel):
    function: str
    x_min: float = -10.0
    x_max: float = 10.0


def _fig_to_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


@app.get("/")
def root():
    return {"status": "ok", "message": "FlutterCalc API is running"}


@app.post("/calculate")
def calculate(req: ExpressionRequest):
    try:
        rezultat = izracunaj_izraz(req.expression)
        return {"expression": req.expression, "result": rezultat}
    except CalculatorError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


@app.post("/solve")
def solve_eq(req: EquationRequest):
    try:
        resenja = resi_jednacinu(req.equation)
        return {"equation": req.equation, "solutions": resenja}
    except CalculatorError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


@app.post("/analyze")
def analyze_function(req: FunctionAnalysisRequest):
    try:
        podaci, fig = analiziraj_tok_za_web(
            req.function, x_min=req.x_min, x_max=req.x_max
        )
        grafik_base64 = _fig_to_base64(fig)
        return {"analysis": podaci, "plot_base64": grafik_base64}
    except CalculatorError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err