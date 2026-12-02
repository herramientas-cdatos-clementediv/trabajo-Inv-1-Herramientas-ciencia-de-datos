"""E1 · MLP d–h–1 propio en Python estándar (math y random; sin NumPy ni bibliotecas de aprendizaje).

Arquitectura: entrada d → capa oculta de h neuronas con tanh → una neurona de salida con sigmoide.
Pérdida: entropía cruzada binaria calculada desde el logit (estable). Optimización: descenso del gradiente
por mini-lotes con gradientes promediados y actualización simultánea de todos los parámetros.

Notación (igual que la guía): z1 = W1·x + b1, a1 = tanh(z1), z2 = W2·a1 + b2, p = sigmoide(z2).
W1 es h×d (fila = neurona oculta), W2 es 1×h (se guarda como lista de h pesos).
"""
import copy
import math
import random


# --------------------------------------------------------------------------------- funciones escalares
def sigmoide(z):
    """Sigmoide estable: no evalúa exp de argumentos positivos grandes."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def bce_desde_logit(z, y):
    """L(y, z) = max(z, 0) − y·z + ln(1 + e^{−|z|}); igual a la BCE con p = sigmoide(z), sin log(0)."""
    if y not in (0, 1):
        raise ValueError(f"Etiqueta no binaria: {y}")
    return max(z, 0.0) - y * z + math.log1p(math.exp(-abs(z)))


def _validar_matriz(X, d):
    for i, x in enumerate(X):
        if len(x) != d:
            raise ValueError(f"Fila {i}: se esperaban {d} características y hay {len(x)}")
        if not all(math.isfinite(v) for v in x):
            raise ValueError(f"Fila {i}: valores no finitos")


# ------------------------------------------------------------------------------------------------ red
class MLP:
    def __init__(self, d, h, semilla=0):
        if d < 1 or h < 1:
            raise ValueError("d y h deben ser positivos")
        self.d, self.h, self.semilla = d, h, semilla
        rng = random.Random(semilla)
        # inicialización uniforme tipo Xavier/Glorot: pesos pequeños, distintos y reproducibles
        l1 = math.sqrt(6.0 / (d + h))
        l2 = math.sqrt(6.0 / (h + 1))
        self.W1 = [[rng.uniform(-l1, l1) for _ in range(d)] for _ in range(h)]
        self.b1 = [0.0] * h
        self.W2 = [rng.uniform(-l2, l2) for _ in range(h)]
        self.b2 = 0.0

    # ---- propagación hacia adelante
    def forward(self, x):
        """Devuelve la caché (x, z1, a1, z2, p) necesaria para retropropagar."""
        z1 = [sum(w * xi for w, xi in zip(fila, x)) + b for fila, b in zip(self.W1, self.b1)]
        a1 = [math.tanh(z) for z in z1]
        z2 = sum(w * a for w, a in zip(self.W2, a1)) + self.b2
        return {"x": x, "z1": z1, "a1": a1, "z2": z2, "p": sigmoide(z2)}

    def perdida(self, X, y):
        """BCE media del conjunto."""
        return sum(bce_desde_logit(self.forward(x)["z2"], yi) for x, yi in zip(X, y)) / len(X)

    # ---- retropropagación
    def backward(self, cache, y):
        """Gradientes de la BCE de un patrón respecto de todos los parámetros (con los pesos actuales).

        δ2 = p − y;  ∂L/∂W2_j = δ2·a1_j;  ∂L/∂b2 = δ2
        δ1_j = W2_j·δ2·(1 − a1_j²);  ∂L/∂W1_jk = δ1_j·x_k;  ∂L/∂b1_j = δ1_j
        """
        d2 = cache["p"] - y
        gW2 = [d2 * a for a in cache["a1"]]
        gb2 = d2
        d1 = [w * d2 * (1.0 - a * a) for w, a in zip(self.W2, cache["a1"])]
        gW1 = [[dj * xk for xk in cache["x"]] for dj in d1]
        gb1 = d1[:]
        return {"W1": gW1, "b1": gb1, "W2": gW2, "b2": gb2}

    def gradientes_lote(self, X, y):
        """Promedio de los gradientes del lote, todos calculados antes de cualquier actualización."""
        n = len(X)
        acc = {"W1": [[0.0] * self.d for _ in range(self.h)], "b1": [0.0] * self.h, "W2": [0.0] * self.h, "b2": 0.0}
        for x, yi in zip(X, y):
            g = self.backward(self.forward(x), yi)
            for j in range(self.h):
                fila_acc, fila_g = acc["W1"][j], g["W1"][j]
                for k in range(self.d):
                    fila_acc[k] += fila_g[k]
                acc["b1"][j] += g["b1"][j]
                acc["W2"][j] += g["W2"][j]
            acc["b2"] += g["b2"]
        acc["W1"] = [[v / n for v in fila] for fila in acc["W1"]]
        acc["b1"] = [v / n for v in acc["b1"]]
        acc["W2"] = [v / n for v in acc["W2"]]
        acc["b2"] /= n
        return acc

    def step(self, g, eta):
        """Actualización simultánea: todos los parámetros con gradientes calculados antes del paso."""
        if not eta > 0:
            raise ValueError("La tasa de aprendizaje debe ser positiva")
        self.W1 = [[w - eta * gw for w, gw in zip(fila, gfila)] for fila, gfila in zip(self.W1, g["W1"])]
        self.b1 = [b - eta * gb for b, gb in zip(self.b1, g["b1"])]
        self.W2 = [w - eta * gw for w, gw in zip(self.W2, g["W2"])]
        self.b2 = self.b2 - eta * g["b2"]

    # ---- entrenamiento e inferencia
    def fit(self, X, y, X_val=None, y_val=None, eta=0.1, lote=32, epocas_max=200, paciencia=25, semilla_orden=0):
        """Entrena por épocas y mini-lotes. Si hay validación, conserva los parámetros de la época con menor
        pérdida de validación y se detiene tras `paciencia` épocas sin mejora (nunca usa el conjunto de prueba).
        """
        _validar_matriz(X, self.d)
        if X_val is not None:
            _validar_matriz(X_val, self.d)
        rng = random.Random(semilla_orden)
        idx = list(range(len(X)))
        historia = []
        mejor = (math.inf, 0, self.parametros())
        sin_mejora = 0
        for ep in range(1, epocas_max + 1):
            rng.shuffle(idx)
            for i in range(0, len(idx), lote):
                b = idx[i:i + lote]
                self.step(self.gradientes_lote([X[k] for k in b], [y[k] for k in b]), eta)
            fila = {"epoca": ep, "perdida_train": self.perdida(X, y), "norma_W1": self._norma(self.W1),
                    "norma_W2": math.sqrt(sum(w * w for w in self.W2))}
            if not math.isfinite(fila["perdida_train"]):
                raise FloatingPointError(f"Pérdida no finita en la época {ep}")
            if X_val is not None:
                fila["perdida_val"] = self.perdida(X_val, y_val)
                if fila["perdida_val"] < mejor[0] - 1e-12:
                    mejor, sin_mejora = (fila["perdida_val"], ep, self.parametros()), 0
                else:
                    sin_mejora += 1
            historia.append(fila)
            if X_val is not None and sin_mejora >= paciencia:
                break
        if X_val is not None:
            self.cargar_parametros(mejor[2])
        return {"historia": historia, "mejor_epoca": mejor[1] if X_val is not None else len(historia),
                "mejor_perdida_val": mejor[0] if X_val is not None else None}

    def predict_proba(self, X):
        _validar_matriz(X, self.d)
        return [self.forward(x)["p"] for x in X]

    def predict(self, X, umbral=0.5):
        if not 0.0 < umbral < 1.0:
            raise ValueError("El umbral debe estar en (0, 1)")
        return [1 if p >= umbral else 0 for p in self.predict_proba(X)]

    # ---- utilidades
    @staticmethod
    def _norma(M):
        return math.sqrt(sum(v * v for fila in M for v in fila))

    def parametros(self):
        return copy.deepcopy({"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2})

    def cargar_parametros(self, p):
        p = copy.deepcopy(p)
        if len(p["W1"]) != self.h or any(len(f) != self.d for f in p["W1"]) or len(p["W2"]) != self.h:
            raise ValueError("Dimensiones de parámetros incompatibles")
        self.W1, self.b1, self.W2, self.b2 = p["W1"], p["b1"], p["W2"], p["b2"]
