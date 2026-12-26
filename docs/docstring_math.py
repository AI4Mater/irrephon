"""Set the formulas of docstrings in LaTeX when the manual is built.

Docstrings are written in plain Unicode, so that help() stays readable in a terminal.
This step replaces the expressions listed below by math roles in the HTML pages.
"""

import re

FORMULAS = {
    # designs and finite differences
    "(F(+hu)+F(-hu)-2F(0))/h² at h→0": r"[F(+hu)+F(-hu)-2F(0)]/h^2\ \text{at}\ h\to0",
    "(F(+δu) - F(-δu))/(2δ)": r"[F(+\delta u)-F(-\delta u)]/(2\delta)",
    "(f(Δu) − f(−Δu)) / (2Δ)": r"[f(\Delta u)-f(-\Delta u)]/(2\Delta)",
    "a + b h²": "a+bh^2",
    "h**(2*r)": "h^{2r}",
    "h**r": "h^r",
    "order h²": r"\text{order}\ h^2",
    "of h²": r"\text{of}\ h^2",
    "O(s²)": "O(s^2)",
    "Reuse F(0)": r"\text{Reuse}\ F(0)",
    "f = −Σ c_a H_a ε": r"f=-\sum_a c_aH_a\varepsilon",
    "f = −Φ(q) ε": r"f=-\Phi(q)\,\varepsilon",
    "f = −Φ ε": r"f=-\Phi\,\varepsilon",
    "f = −Φε": r"f=-\Phi\,\varepsilon",
    "−Φε": r"-\Phi\,\varepsilon",
    "-Φu": r"-\Phi u",
    "Φ(q) = Σ_a c_a H_a(q)": r"\Phi(q)=\sum_a c_aH_a(q)",
    "Φ(q) = Σ c_a H_a(q)": r"\Phi(q)=\sum_a c_aH_a(q)",
    "-(H_a(q) ε(q))": r"-H_a(q)\,\varepsilon(q)",
    "Re(e^{2π i q·C} ε)": r"\mathrm{Re}(e^{2\pi iq\cdot C}\varepsilon)",
    "+Δ and −Δ": r"+\Delta\ \text{and}\ {-\Delta}",
    "±Δ": r"\pm\Delta",
    "Δ²": r"\Delta^2",
    "atoms**cost_exponent": r"\mathtt{atoms}^{\mathtt{cost\_exponent}}",
    "atoms**exponent": r"\mathtt{atoms}^{\mathtt{exponent}}",
    "N >= 4": r"N\ge4",
    "u_sym = rows @ u": r"u_{\mathrm{sym}}=\mathtt{rows}\,u",
    "copy × partner": r"\text{copy}\times\text{partner}",
    "multiplicity × multiplicity": r"\text{multiplicity}\times\text{multiplicity}",
    "n_atoms×3": r"\mathtt{n\_atoms}\times3",
    "c_a": "c_a",
    "H_a": "H_a",
    # force constants and symmetry
    "sum_{R, κ'} Φ(κ, κ'; R) = 0": r"\sum_{R,\kappa'}\Phi(\kappa,\kappa';R)=0",
    "sum_{κ', R} Φ(κ, κ'; R) = 0": r"\sum_{\kappa',R}\Phi(\kappa,\kappa';R)=0",
    "sum_{R, κ'} Φ(κ, κ'; R)": r"\sum_{R,\kappa'}\Phi(\kappa,\kappa';R)",
    "Φ(κ, κ'; R) = Φ(κ', κ; −R)^T": r"\Phi(\kappa,\kappa';R)=\Phi(\kappa',\kappa;-R)^T",
    "Φ(κ', κ; −R) = Φ(κ, κ'; R)^T": r"\Phi(\kappa',\kappa;-R)=\Phi(\kappa,\kappa';R)^T",
    "||A(R + x_κ' − x_κ)||": r"\lVert A(R+x_{\kappa'}-x_\kappa)\rVert",
    "Φ(Rᵀ q) = U(g; q)† Φ(q) U(g; q)": r"\Phi(R^Tq)=U(g;q)^\dagger\,\Phi(q)\,U(g;q)",
    "Φ(−q) = Φ(q)*": r"\Phi(-q)=\Phi(q)^*",
    "M^{-1/2} Φ(q) M^{-1/2}": r"M^{-1/2}\,\Phi(q)\,M^{-1/2}",
    "Φ = 0": r"\Phi=0",
    "dΦ/ds": r"d\Phi/ds",
    "Φ(q)": r"\Phi(q)",
    "s_κ' - s_κ": r"s_{\kappa'}-s_\kappa",
    "x_κ - s_κ": r"x_\kappa-s_\kappa",
    "exp(2π i q · (x_κ' − R x_κ))": r"\exp[2\pi iq\cdot(x_{\kappa'}-Rx_\kappa)]",
    "exp(2π i q · (v + w − v_k − T))": r"\exp[2\pi iq\cdot(v+w-v_k-T)]",
    "exp(2π i (q − Rᵀ q) · w)": r"\exp[2\pi i(q-R^Tq)\cdot w]",
    "exp(2π i q · v)": r"\exp(2\pi iq\cdot v)",
    "R x + v ≈ x_image + L": r"Rx+v\approx x_{\mathrm{image}}+L",
    "x → W x + w": r"x\to Wx+w",
    "U(g) U(h) = α(g, h) U(k)": r"U(g)\,U(h)=\alpha(g,h)\,U(k)",
    "Rᵀq = ±q + G": r"R^Tq=\pm q+G",
    "Rᵀ q and −Rᵀ q": r"R^Tq\ \text{and}\ {-R^Tq}",
    "e_α(κ | q)": r"e_\alpha(\kappa\,|\,q)",
    "{R | v}": r"\{R\,|\,v\}",
    "3κ+α": r"3\kappa+\alpha",
    "s_κ": r"s_\kappa",
    "x_κ": r"x_\kappa",
    "Sᵀ q": "S^Tq",
    "S^T q": "S^Tq",
    "Rᵀ": "R^T",
    "q → −q": r"q\to-q",
    "[0, 1)": "[0,1)",
    "n nᵀ": "nn^T",
    "N−1": "N-1",
    "N = 2": "N=2",
    "0 or −1": r"0\ \text{or}\ {-1}",
    "H = Σ_g Γ(g) X Γ(g)†": r"H=\sum_g\Gamma(g)\,X\,\Gamma(g)^\dagger",
    "Γ(g, −q) H Γ(g, −q)† = H*": r"\Gamma(g,-q)\,H\,\Gamma(g,-q)^\dagger=H^*",
    "Γ(g, −q)": r"\Gamma(g,-q)",
    "Γ(g)": r"\Gamma(g)",
    "Γ D Γ†": r"\Gamma D\Gamma^\dagger",
    "tr(ρ(g)²)": r"\mathrm{tr}(\rho(g)^2)",
    "g²": "g^2",
    "Σ m²": r"\sum m^2",
    "(3n)²": "(3n)^2",
    "m(m + 1)/2": "m(m+1)/2",
    "D = sum_j theta_j d_j": r"D=\sum_j\theta_jd_j",
    "D = sum_i couplings[i] * values[i]": r"D=\sum_i\mathtt{couplings}[i]\,\mathtt{values}[i]",
    "u(R) = sum_q exp(+2πi q.R) u(q)": r"u(R)=\sum_q e^{+2\pi iq\cdot R}\,u(q)",
    "blocks[a,t,b,u,c]": r"\mathtt{blocks}[a,t,b,u,c]",
    "(0a,tb,uc)": "(0a,tb,uc)",
    "(3, 3n, 3n)": "(3,3n,3n)",
    "(3 n, 3 n)": "(3n,3n)",
    "x' = R x + v": "x'=Rx+v",
    "{R|v}{S|w} = {E|T}{R_k|v_k}": r"\{R|v\}\{S|w\}=\{E|T\}\{R_k|v_k\}",
    "v_k": "v_k",
    "L / gcd(L q, L)": r"L/\gcd(Lq,L)",
    "L q": "Lq",
    "U(g; q)": "U(g;q)",
    "D(q)": "D(q)",
    "(-q, p, q-p)": "(-q,p,q-p)",
    "u(q1) u(q2) u(q3)": r"u(q_1)\,u(q_2)\,u(q_3)",
    "F(0)": "F(0)",
    "-n to n": r"-n\ \text{to}\ n",
    "to -q": r"\text{to}\ {-q}",
    "where a has": r"\text{where}\ a\ \text{has}",
    "columns of A": r"\text{columns of}\ A",
    "1/N": "1/N",
    "N - 1": "N-1",
    "(probes,N-1,*shape)": r"(\mathrm{probes},N-1,\ldots)",
    "N-tuples": r"N\text{-tuples}",
    "N-tensors": r"N\text{-tensors}",
    "(3,)*N": r"(3,\ldots,3)",
    "N-eta": r"N-\eta",
    "row r-1": r"\text{row}\ r-1",
    "Row r-1": r"\text{Row}\ r-1",
    # strain
    "s(Er + z)": "s(Er+z)",
    "sE": "sE",
    "P/d": "P/d",
    "dD/ds": "dD/ds",
    "F=I+epsilon_A*P/d": r"F=I+\epsilon_AP/d",
    "F = I + tE": "F=I+tE",
    "F = exp(sE)": r"F=\exp(sE)",
    "exp(strains[i] E) A": r"\exp(\mathtt{strains}[i]\,E)\,A",
    "exp(s E) A": r"\exp(sE)\,A",
    "exp(sE)A": r"\exp(sE)\,A",
    "exp(s E)": r"\exp(sE)",
    "s^n/n!": "s^n/n!",
    "n = 1": "n=1",
    "E²": "E^2",
    "-d ln ω/ds": r"-d\ln\omega/ds",
    "dω²/ds": r"d\omega^2/ds",
    "dλ/ds": r"d\lambda/ds",
    "λ = ω²": r"\lambda=\omega^2",
    "mω²": r"m\omega^2",
    "ω²": r"\omega^2",
    "ω/2π": r"\omega/2\pi",
    # dipole term
    "dC̃^DD/dK": r"d\tilde C^{DD}/dK",
    "C̃^DD(q)": r"\tilde C^{DD}(q)",
    "C̃^DD": r"\tilde C^{DD}",
    "Σ_κ' C̃(Γ)": r"\sum_{\kappa'}\tilde C(\Gamma)",
    "C(-q) = C(q)*": "C(-q)=C(q)^*",
    "C̃": r"\tilde C",
    "exp(2π i K · (r_κ − r_κ'))": r"\exp[2\pi iK\cdot(r_\kappa-r_{\kappa'})]",
    "K = q + G": "K=q+G",
    "(Z q)_α = Σ_α' q_α' born[κ, α', α]": (
        r"(Zq)_\alpha=\sum_{\alpha'}q_{\alpha'}\,\mathtt{born}[\kappa,\alpha',\alpha]"
    ),
    "∓step": r"\mp\mathtt{step}",
    "∓steps[i]": r"\mp\mathtt{steps}[i]",
    # interactions
    "1/(4πΓ)": r"1/(4\pi\Gamma)",
    "1/(4π hwhm)": r"1/(4\pi\,\mathtt{hwhm})",
    "2Γ": r"2\Gamma",
    "q - p": "q-p",
}
UNITS = {
    "eV/Å²/amu": r"\mathrm{eV}/(\mathrm{Å}^2\,\mathrm{amu})",
    "eV/Å^N": r"\mathrm{eV}/\mathrm{Å}^N",
    "eV/Å³": r"\mathrm{eV}/\mathrm{Å}^3",
    "eV/Å²": r"\mathrm{eV}/\mathrm{Å}^2",
    "eV/Å": r"\mathrm{eV}/\mathrm{Å}",
    "cycles/Å": r"\mathrm{cycles}/\mathrm{Å}",
    "Temperature in K": r"\text{Temperature in}\ \mathrm{K}",
    "1/Å": r"\mathrm{Å}^{-1}",
    "Å³": r"\mathrm{Å}^3",
    "0.01 Å": r"0.01\ \mathrm{Å}",
    "Å": r"\mathrm{Å}",
    "W/(m K)": r"\mathrm{W}/(\mathrm{m\,K})",
    "µm": r"\mathrm{\mu m}",
    "eV": r"\mathrm{eV}",
    "THz": r"\mathrm{THz}",
    "ps": r"\mathrm{ps}",
    "amu": r"\mathrm{amu}",
}
SYMBOLS = {
    "κ'": r"\kappa'", "κ": r"\kappa", "Φ": r"\Phi", "Ψ": r"\Psi", "Θ": r"\Theta", "Γ": r"\Gamma",
    "Δ": r"\Delta", "ε": r"\varepsilon", "λ": r"\lambda", "ω": r"\omega", "σ": r"\sigma",
    "√2": r"\sqrt2", "±q": r"\pm q", "−q": "-q", "−1": "-1", "+1": "+1",
}  # fmt: skip
# Words inside a formula are set as ordinary text between two formulas.
WORDS = re.compile(r"(?:\\ )?\\text\{([^}]*)\}(?:\\ )?")

TABLE = {**FORMULAS, **UNITS, **SYMBOLS}
# A single letter is a symbol, except in "C order" and as the unit in "Temperature in K".
LETTER = re.compile(r"(?<![\w'./(=*|\[-])([b-zB-HJ-Z])(?! order\b)(?![\w'/(=*|\]]|-point|-major|\.\w)")
WORD = r"[A-Za-z0-9_]"


def _guard(key):
    """A key that starts or ends with a letter or digit must not be part of a longer word."""
    left = rf"(?<!{WORD})" if re.match(WORD, key) else ""
    right = rf"(?!{WORD})" if re.match(WORD, key[-1]) else ""
    return left + re.escape(key) + right


PATTERN = re.compile("|".join(_guard(key) for key in sorted(TABLE, key=len, reverse=True)))
PROTECTED = re.compile(r"(^\s*:[a-z]+ [^:]*:|``.*?``|:[\w:]+:`[^`]*`|`[^`]*`_{0,2}|https?://\S+)")
KEYWORD = re.compile(r"(?<![\w`])(\w+=(?:True|False|None|\d+(?:,\d+)*|'\w+'|\"\w+\"))(?![\w`])")
SIZES = re.compile(r"(?<![\w`])(\d*\w?)((?: ?× ?\d*[a-z]?(?![a-z]))+)(?!\w)")
POWER = re.compile(r"(?<![\w.])(\d(?:\.\d+)?)e(-?)0*(\d+)(?!\w)")


PERCENT = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)%")


def _role(latex, before, after):
    """A math role, separated from adjacent characters as reStructuredText requires."""
    left = "" if not before or before in " ([{<-/'\":" else "\\ "
    right = "" if not after or after in " )]}>-/'\":.,;!?" else "\\ "
    return f"{left}:math:`{latex}`{right}"


def _phrase(latex, before, after):
    """Formulas and the words between them, for example "-n to n"."""
    parts = [part.strip() for part in WORDS.split(latex)]
    if len(parts) == 1:
        return _role(latex, before, after)
    pieces = [
        part if i % 2 else f":math:`{part}`" for i, part in enumerate(parts) if part
    ]
    if parts[-1] == "" and parts[-2].startswith("-"):
        pieces[-2:] = [pieces[-2] + "\\ " + pieces[-1]]
    return " ".join(pieces)


def _replace(pattern, latex, text):
    def role(match):
        start, end = match.span()
        return _phrase(latex(match), text[start - 1 : start], text[end : end + 1])

    return pattern.sub(role, text)


def _outside(function, text):
    """Apply a function to the parts of a line that are neither code nor roles."""
    parts = PROTECTED.split(text)
    parts[::2] = [function(part) for part in parts[::2]]
    return "".join(parts)


def _power(match):
    mantissa = "" if match[1] == "1" else match[1] + r"\times"
    return f"{mantissa}10^{{{match[2]}{match[3]}}}"


def convert(line):
    """One line of a docstring with its formulas as math roles."""
    line = line.replace("forces(S,u)", "``forces(S,u)``")
    line = line.replace("±`delta`", ":math:`\\pm\\mathtt{delta}`")
    line = _outside(lambda part: KEYWORD.sub(r"``\1``", part), line)
    line = _outside(lambda part: _replace(PATTERN, lambda m: TABLE[m[0]], part), line)
    line = _outside(lambda part: _replace(POWER, _power, part), line)
    line = _outside(lambda part: _replace(PERCENT, lambda m: m[1] + r"\%", part), line)
    line = _outside(
        lambda part: _replace(SIZES, lambda m: re.sub(r" ?× ?", r"\\times ", m[0]), part)
        if re.search(r"[\dnm] ?×", part)
        else part,
        line,
    )
    return _outside(lambda part: _replace(LETTER, lambda m: m[1], part), line)


def process(app, what, name, obj, options, lines):
    """Convert a docstring, except for displayed math, examples and literal blocks."""
    block = None
    for i, line in enumerate(lines):
        indent = len(line) - len(line.lstrip())
        if block is not None and line.strip() and indent <= block:
            block = None
        if line.lstrip().startswith(".. math::") or line.rstrip().endswith("::"):
            block = indent
        elif block is None and not line.lstrip().startswith((">>>", "..", ":type", ":rtype")):
            lines[i] = convert(line)


def setup(app):
    """Run after napoleon, which turns the sections of a docstring into fields."""
    app.connect("autodoc-process-docstring", process, priority=900)
    return {"parallel_read_safe": True}
