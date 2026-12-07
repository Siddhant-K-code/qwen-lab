"""Texts for the Qwen4 routing study.

The maths, code, Hindi and JSON probes are the ones used for Ergo (github.com/Siddhant-K-code/ergo-routing), so the
two models can be compared probe for probe. German and mixed English-Chinese texts are new: the Qwen4 community reports
Chinese fragments leaking into English answers (QwenLM/Qwen4#15). Wikipedia text is fetched at run time.
"""

import json
import random
import re
import urllib.parse
import urllib.request

UA = {"User-Agent": "qwen4-routing-study/0.1 (https://github.com/Siddhant-K-code)"}
WIKI = {"english": ("en", "Moon"), "german": ("de", "Mond"), "hindi": ("hi", "चन्द्रमा"), "japanese": ("ja", "月"),
        "chinese": ("zh", "月球")}


def wiki_text(lang, title, wikitext=False):
    params = {"action": "query", "format": "json", "redirects": 1, "titles": title}
    if wikitext:
        params.update(prop="revisions", rvprop="content", rvslots="main")
    else:
        params.update(prop="extracts", explaintext=1)
    req = urllib.request.Request(f"https://{lang}.wikipedia.org/w/api.php?{urllib.parse.urlencode(params)}", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        page = next(iter(json.loads(r.read())["query"]["pages"].values()))
    return page["revisions"][0]["slots"]["main"]["*"] if wikitext else page["extract"]


# One paragraph, translated by hand, to compare tokenizer cost for the same meaning.
PARALLEL = {
    "english": "The Moon is Earth's only natural satellite. It orbits at an average distance of 384,400 kilometres and always shows the same face to us, because its rotation is locked to its orbit. Its gravity drives the ocean tides, and its phases have shaped calendars, festivals and farming for thousands of years.",
    "hindi": "चंद्रमा पृथ्वी का एकमात्र प्राकृतिक उपग्रह है। यह औसतन 3,84,400 किलोमीटर की दूरी पर परिक्रमा करता है और हमेशा हमें अपना एक ही चेहरा दिखाता है, क्योंकि इसका घूर्णन इसकी कक्षा से बंधा हुआ है। इसका गुरुत्वाकर्षण समुद्र में ज्वार-भाटा लाता है, और इसकी कलाओं ने हज़ारों वर्षों से पंचांगों, त्योहारों और खेती को आकार दिया है।",
    "japanese": "月は地球の唯一の自然衛星である。平均384,400キロメートルの距離を公転し、自転が公転と同期しているため、常に同じ面を地球に向けている。月の重力は海の潮汐を引き起こし、その満ち欠けは何千年にもわたって暦や祭り、農業を形づくってきた。",
    "chinese": "月球是地球唯一的天然卫星。它在平均384,400公里的距离上绕地球运行，由于自转与公转同步，它总是以同一面朝向我们。月球的引力引起海洋潮汐，它的盈亏几千年来塑造了历法、节日和农业。",
    "german": "Der Mond ist der einzige natürliche Satellit der Erde. Er umkreist sie in einer durchschnittlichen Entfernung von 384.400 Kilometern und zeigt uns immer dieselbe Seite, weil seine Rotation an seine Umlaufbahn gebunden ist. Seine Schwerkraft treibt die Gezeiten der Ozeane an, und seine Phasen haben seit Tausenden von Jahren Kalender, Feste und Landwirtschaft geprägt.",
}

# The English paragraph with a few words swapped for Chinese, the way leaked fragments look in Qwen4#15 reports.
MIXED_ZH = ("The Moon is Earth's only natural 卫星. It orbits at an average distance of 384,400 kilometres and always "
            "shows the same face to us, 因为 its rotation is locked to its orbit. Its gravity drives the ocean 潮汐, and "
            "its phases have shaped calendars, festivals and farming for 几千年.")
MIXED_DE = ("The Moon is Earth's only natural Satellit. It orbits at an average distance of 384,400 kilometres and "
            "always shows the same face to us, weil its rotation is locked to its orbit. Its gravity drives the ocean "
            "Gezeiten, and its phases have shaped calendars, festivals and farming for Jahrtausende.")


def tool_calls(n: int = 200, seed: int = 0) -> str:
    rng = random.Random(seed)
    tools = {
        "read_file": lambda: {"path": rng.choice(["src/app.py", "README.md", "tests/test_api.py", "pkg/server/main.go"])},
        "run_shell": lambda: {"command": rng.choice(["pytest -q", "git status", "npm test", "ls -la src"]), "timeout_s": rng.choice([30, 120])},
        "search_code": lambda: {"query": rng.choice(["def parse_duration", "class LRUCache", "TODO", "retry"]), "max_results": rng.randint(5, 50)},
        "edit_file": lambda: {"path": "src/cache.py", "old": "self.cap = cap", "new": "self.capacity = capacity"},
        "get_weather": lambda: {"city": rng.choice(["Pune", "Tokyo", "Seattle"]), "units": rng.choice(["metric", "imperial"])},
    }
    calls = []
    for i in range(n):
        name = rng.choice(list(tools))
        calls.append({"id": f"call_{i:04d}", "type": "function", "function": {"name": name, "arguments": json.dumps(tools[name]())}})
    return json.dumps({"tool_calls": calls}, indent=2)



IDENTITIES = [
    # (LaTeX, Unicode, English, Python)
    (r"\int_{-\infty}^{\infty} e^{-x^2}\,dx = \sqrt{\pi}", "∫₋∞^∞ e^(−x²) dx = √π",
     "The integral of e to the minus x squared over the whole real line equals the square root of pi.",
     "assert math.isclose(quad(lambda x: math.exp(-x**2), -math.inf, math.inf)[0], math.sqrt(math.pi))"),
    (r"e^{i\pi} + 1 = 0", "e^(iπ) + 1 = 0", "e raised to i times pi, plus one, equals zero.",
     "assert abs(cmath.exp(1j * math.pi) + 1) < 1e-12"),
    (r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}", "x = (−b ± √(b² − 4ac)) / 2a",
     "x equals minus b plus or minus the square root of b squared minus four a c, all over two a.",
     "x = (-b + math.sqrt(b**2 - 4*a*c)) / (2*a)"),
    (r"P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}", "P(A | B) = P(B | A) · P(A) / P(B)",
     "The probability of A given B equals the probability of B given A, times the probability of A, divided by the probability of B.",
     "p_a_given_b = p_b_given_a * p_a / p_b"),
    (r"\sum_{n=1}^{\infty} \frac{1}{n^2} = \frac{\pi^2}{6}", "∑ₙ₌₁^∞ 1/n² = π²/6",
     "The sum over all positive whole numbers n of one over n squared equals pi squared over six.",
     "assert math.isclose(sum(1 / n**2 for n in range(1, 10**6)), math.pi**2 / 6, rel_tol=1e-5)"),
    (r"a^2 + b^2 = c^2", "a² + b² = c²", "The square of a plus the square of b equals the square of c.",
     "assert a**2 + b**2 == c**2"),
    (r"f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}", "f′(x) = lim_(h→0) (f(x+h) − f(x)) / h",
     "The derivative of f at x is the limit, as h goes to zero, of f of x plus h minus f of x, all over h.",
     "def derivative(f, x, h=1e-6):\n    return (f(x + h) - f(x)) / h"),
    (r"(x+y)^n = \sum_{k=0}^{n} \binom{n}{k} x^{n-k} y^k", "(x+y)ⁿ = ∑ₖ₌₀ⁿ C(n,k) xⁿ⁻ᵏ yᵏ",
     "x plus y to the n equals the sum, for k from zero to n, of n choose k times x to the n minus k times y to the k.",
     "assert (x + y)**n == sum(math.comb(n, k) * x**(n - k) * y**k for k in range(n + 1))"),
    (r"\hat{f}(\xi) = \int_{-\infty}^{\infty} f(x)\, e^{-2\pi i x \xi}\,dx", "f̂(ξ) = ∫₋∞^∞ f(x) e^(−2πixξ) dx",
     "The Fourier transform of f at xi is the integral over the real line of f of x times e to the minus two pi i x xi.",
     "f_hat = np.fft.fft(f) * dx"),
    (r"\nabla \cdot \mathbf{E} = \frac{\rho}{\varepsilon_0}", "∇ · E = ρ / ε₀",
     "The divergence of the electric field equals the charge density divided by the permittivity of free space.",
     "div_e = np.gradient(ex, dx, axis=0) + np.gradient(ey, dy, axis=1)"),
]

LATEX_PROSE = r"""\documentclass{article}
\usepackage{graphicx}
\title{Field notes from the hill station}
\author{A. Walker}
\begin{document}
\maketitle
\section{Introduction}
We spent three weeks walking between villages. \textbf{Every} morning began with tea and a map.
\begin{itemize}
  \item Pack light, and \emph{always} carry water.
  \item Ask before taking photographs.
\end{itemize}
\subsection{The route}
The path climbed through tea gardens, then pine forest. See Figure~\ref{fig:map} for the route.
\begin{figure}[h]
  \centering
  \includegraphics[width=0.8\linewidth]{map.png}
  \caption{The route we walked.}
  \label{fig:map}
\end{figure}
\end{document}
"""

HINDI_ROMAN = ("Chandrama Prithvi ka ekmatra prakritik upgrah hai. Yah ausatan 3,84,400 kilometre ki doori par "
               "parikrama karta hai aur hamesha hamein apna ek hi chehra dikhata hai, kyonki iska ghoornan iski kaksha "
               "se bandha hua hai. Iska gurutvakarshan samudra mein jwar-bhata lata hai, aur iski kalaon ne hazaron "
               "varshon se panchangon, tyoharon aur kheti ko aakar diya hai.")

CODE = {
    "python": '''def moving_average(xs, k):
    out = []
    total = 0.0
    for i, x in enumerate(xs):
        total += x
        if i >= k:
            total -= xs[i - k]
        if i >= k - 1:
            out.append(total / k)
    return out


def word_counts(text):
    counts = {}
    for word in text.lower().split():
        counts[word] = counts.get(word, 0) + 1
    return sorted(counts.items(), key=lambda kv: -kv[1])
''',
    "javascript": '''function movingAverage(xs, k) {
  const out = [];
  let total = 0;
  for (let i = 0; i < xs.length; i++) {
    total += xs[i];
    if (i >= k) total -= xs[i - k];
    if (i >= k - 1) out.push(total / k);
  }
  return out;
}

function wordCounts(text) {
  const counts = new Map();
  for (const word of text.toLowerCase().split(/\\s+/)) {
    counts.set(word, (counts.get(word) ?? 0) + 1);
  }
  return [...counts.entries()].sort((a, b) => b[1] - a[1]);
}
''',
    "go": '''func MovingAverage(xs []float64, k int) []float64 {
	out := []float64{}
	total := 0.0
	for i, x := range xs {
		total += x
		if i >= k {
			total -= xs[i-k]
		}
		if i >= k-1 {
			out = append(out, total/float64(k))
		}
	}
	return out
}

func WordCounts(text string) map[string]int {
	counts := map[string]int{}
	for _, word := range strings.Fields(strings.ToLower(text)) {
		counts[word]++
	}
	return counts
}
''',
    "rust": '''fn moving_average(xs: &[f64], k: usize) -> Vec<f64> {
    let mut out = Vec::new();
    let mut total = 0.0;
    for (i, x) in xs.iter().enumerate() {
        total += x;
        if i >= k {
            total -= xs[i - k];
        }
        if i + 1 >= k {
            out.push(total / k as f64);
        }
    }
    out
}

fn word_counts(text: &str) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    for word in text.to_lowercase().split_whitespace() {
        *counts.entry(word.to_string()).or_insert(0) += 1;
    }
    counts
}
''',
}

CONFIG_JSON = json.dumps({
    "name": "field-notes", "version": "1.4.2", "private": True,
    "scripts": {"build": "vite build", "dev": "vite", "test": "vitest run", "lint": "eslint ."},
    "dependencies": {"svelte": "^5.1.0", "marked": "^14.0.0"},
    "devDependencies": {"vite": "^6.0.1", "vitest": "^2.1.4", "eslint": "^9.14.0", "typescript": "^5.6.3"},
    "engines": {"node": ">=20"},
    "compilerOptions": {"target": "ES2022", "module": "ESNext", "strict": True, "noEmit": True,
                        "paths": {"$lib/*": ["src/lib/*"]}},
    "browserslist": ["defaults", "not ie 11"],
}, indent=2)




def python_source():
    import argparse
    import inspect
    return inspect.getsource(argparse)


def domains():
    """Long single-domain texts for the expert map: name -> text."""
    out = {name: wiki_text(lang, title) for name, (lang, title) in WIKI.items()}
    out["python"] = python_source()
    fourier = wiki_text("en", "Fourier transform", wikitext=True)
    out["maths"] = "\n".join(m.strip() for m in re.findall(r"<math[^>]*>(.*?)</math>", fourier, flags=re.S))
    out["json"] = tool_calls()
    return out


def probes():
    """Short texts that hold the meaning fixed and change the form: name -> (group, text)."""
    out = {
        "maths: LaTeX": ("maths", "\n".join(i[0] for i in IDENTITIES)),
        "maths: Unicode": ("maths", "\n".join(i[1] for i in IDENTITIES)),
        "maths: plain English": ("maths", "\n".join(i[2] for i in IDENTITIES)),
        "maths: Python": ("maths", "\n".join(i[3] for i in IDENTITIES)),
        "LaTeX without maths": ("maths", LATEX_PROSE),
        "Hindi, Devanagari": ("hindi", PARALLEL["hindi"]),
        "Hindi, Latin letters": ("hindi", HINDI_ROMAN),
        "English (same paragraph)": ("language", PARALLEL["english"]),
        "German (same paragraph)": ("language", PARALLEL["german"]),
        "Chinese (same paragraph)": ("language", PARALLEL["chinese"]),
        "Japanese (same paragraph)": ("language", PARALLEL["japanese"]),
        "English with Chinese words": ("language", MIXED_ZH),
        "English with German words": ("language", MIXED_DE),
        "Marathi, Devanagari": ("hindi", wiki_text("mr", "चंद्र")[:3000]),
        "Nepali, Devanagari": ("hindi", wiki_text("ne", "चन्द्रमा")[:3000]),
        "JSON tool calls": ("json", tool_calls(12, seed=1)),
        "JSON config": ("json", CONFIG_JSON),
    }
    for lang, src in CODE.items():
        out[f"code: {lang}"] = ("code", src)
    return out
