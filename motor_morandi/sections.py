from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable, Iterable

import numpy as np


class InputError(ValueError):
    """Raised when an input is geometrically or physically invalid."""


@dataclass(frozen=True)
class ElasticMaterial:
    name: str
    E: float  # kN/m2
    nu: float
    gamma: float  # kN/m3
    fc_mpa: float | None = None
    fu_mpa: float | None = None
    source: str = ""

    def __post_init__(self) -> None:
        if self.E <= 0:
            raise InputError(f"E debe ser positivo para {self.name}.")
        if not (-0.99 < self.nu < 0.50):
            raise InputError(f"ν inválido para {self.name}: {self.nu}")
        if self.gamma < 0:
            raise InputError(f"γ no puede ser negativo para {self.name}.")

    @property
    def G(self) -> float:
        return self.E / (2.0 * (1.0 + self.nu))

    def to_record(self) -> dict[str, object]:
        return {
            "Material": self.name,
            "E (MPa)": self.E / 1000.0,
            "G (MPa)": self.G / 1000.0,
            "ν": self.nu,
            "γ (kN/m³)": self.gamma,
            "f'c / resistencia (MPa)": self.fc_mpa,
            "fu (MPa)": self.fu_mpa,
            "Fuente": self.source,
        }


@dataclass(frozen=True)
class SectionProperties:
    name: str
    A_stiffness: float  # m2, preserves axial flexibility
    A_mass: float  # m2, preserves volume/weight
    I: float  # m4, preserves bending flexibility
    Av: float  # m2, effective shear area used by Timoshenko element
    source: str
    method: str
    J: float | None = None

    def __post_init__(self) -> None:
        for label, value in (
            ("A_stiffness", self.A_stiffness),
            ("A_mass", self.A_mass),
            ("I", self.I),
            ("Av", self.Av),
        ):
            if value <= 0:
                raise InputError(f"{label} debe ser positivo en {self.name}.")

    def to_record(self) -> dict[str, object]:
        return {
            "Elemento": self.name,
            "A rigidez (m²)": self.A_stiffness,
            "A peso (m²)": self.A_mass,
            "I (m⁴)": self.I,
            "Av (m²)": self.Av,
            "J (m⁴)": self.J,
            "Método equivalente": self.method,
            "Fuente": self.source,
            "Sección constante": "Sí",
        }


@dataclass(frozen=True)
class CellularDeckInput:
    total_width: float = 18.0
    total_depth: float = 4.50
    top_slab: float = 0.16
    bottom_slab: float = 0.16
    web_thickness: float = 0.30
    n_webs: int = 6
    source: str = (
        "Goyache Palomino (2019), pp. 24-25 y 60-61: tablero de 18 m, "
        "canto 4.50 m, losas de 0.16 m, seis nervios y espesor constante "
        "adoptado de 0.30 m para el modelo."
    )

    def properties(self) -> SectionProperties:
        B = self.total_width
        h = self.total_depth
        tt = self.top_slab
        tb = self.bottom_slab
        tw = self.web_thickness
        nw = self.n_webs
        if min(B, h, tt, tb, tw) <= 0 or nw < 2:
            raise InputError("Geometría inválida del tablero celular.")
        clear_web_height = h - tt - tb
        if clear_web_height <= 0:
            raise InputError("Las losas ocupan todo el canto del tablero.")

        # Exact area of the simplified six-web constant section.
        A_top = B * tt
        A_bottom = B * tb
        A_webs = nw * tw * clear_web_height
        A = A_top + A_bottom + A_webs

        # Neutral axis for potentially unequal slab thicknesses.
        y_bottom = tb / 2.0
        y_web = tb + clear_web_height / 2.0
        y_top = h - tt / 2.0
        ybar = (
            A_bottom * y_bottom + A_webs * y_web + A_top * y_top
        ) / A

        I_bottom = B * tb**3 / 12.0 + A_bottom * (y_bottom - ybar) ** 2
        I_webs = nw * (
            tw * clear_web_height**3 / 12.0
            + tw * clear_web_height * (y_web - ybar) ** 2
        )
        I_top = B * tt**3 / 12.0 + A_top * (y_top - ybar) ** 2
        I = I_bottom + I_webs + I_top

        # The vertical shear is carried primarily by the documented webs.
        Av = A_webs

        return SectionProperties(
            name="Tablero celular equivalente",
            A_stiffness=A,
            A_mass=A,
            I=I,
            Av=Av,
            J=None,
            source=self.source,
            method=(
                "Sección celular agregada exacta dentro de la simplificación "
                "documentada: dos losas continuas + seis almas constantes."
            ),
        )


@dataclass(frozen=True)
class LinearTaperRectangle:
    name: str
    b0: float
    h0: float
    b1: float
    h1: float
    source: str
    shear_area_ratio: float = 1.0

    def _validate(self) -> None:
        if min(self.b0, self.h0, self.b1, self.h1) <= 0:
            raise InputError(f"Dimensiones inválidas en {self.name}.")
        if not (0 < self.shear_area_ratio <= 1.0):
            raise InputError("El factor de área cortante debe estar en (0,1].")

    def b(self, s: np.ndarray) -> np.ndarray:
        return self.b0 + (self.b1 - self.b0) * s

    def h(self, s: np.ndarray) -> np.ndarray:
        return self.h0 + (self.h1 - self.h0) * s

    def A(self, s: np.ndarray) -> np.ndarray:
        return self.b(s) * self.h(s)

    def I(self, s: np.ndarray) -> np.ndarray:
        # Bending in the longitudinal elevation plane.
        return self.b(s) * self.h(s) ** 3 / 12.0

    def properties(self, quadrature_order: int = 80) -> SectionProperties:
        self._validate()
        s, w = _gauss_01(quadrature_order)
        A_vals = self.A(s)
        I_vals = self.I(s)

        A_mass = float(np.sum(w * A_vals))
        A_harmonic = float(1.0 / np.sum(w / A_vals))
        I_harmonic = float(1.0 / np.sum(w / I_vals))
        Av = self.shear_area_ratio * A_harmonic

        return SectionProperties(
            name=self.name,
            A_stiffness=A_harmonic,
            A_mass=A_mass,
            I=I_harmonic,
            Av=Av,
            J=None,
            source=self.source,
            method=(
                "Equivalencia energética: media armónica de A e I para conservar "
                "flexibilidades axial y flexional; media aritmética de A para peso."
            ),
        )


@dataclass(frozen=True)
class TaperSegment:
    relative_length: float
    b0: float
    h0: float
    b1: float
    h1: float


@dataclass(frozen=True)
class PiecewiseTaperRectangle:
    name: str
    segments: tuple[TaperSegment, ...]
    source: str
    shear_area_ratio: float = 1.0

    def properties(self, quadrature_order: int = 60) -> SectionProperties:
        if not self.segments:
            raise InputError(f"No hay segmentos en {self.name}.")
        total_length = sum(seg.relative_length for seg in self.segments)
        if total_length <= 0:
            raise InputError(f"Longitud total inválida en {self.name}.")

        integral_A = 0.0
        integral_inv_A = 0.0
        integral_inv_I = 0.0
        s, w = _gauss_01(quadrature_order)
        for seg in self.segments:
            if seg.relative_length <= 0 or min(seg.b0, seg.h0, seg.b1, seg.h1) <= 0:
                raise InputError(f"Segmento inválido en {self.name}.")
            b = seg.b0 + (seg.b1 - seg.b0) * s
            h = seg.h0 + (seg.h1 - seg.h0) * s
            A = b * h
            I = b * h**3 / 12.0
            Lr = seg.relative_length
            integral_A += Lr * float(np.sum(w * A))
            integral_inv_A += Lr * float(np.sum(w / A))
            integral_inv_I += Lr * float(np.sum(w / I))

        A_mass = integral_A / total_length
        A_eq = total_length / integral_inv_A
        I_eq = total_length / integral_inv_I
        Av = self.shear_area_ratio * A_eq
        return SectionProperties(
            name=self.name,
            A_stiffness=A_eq,
            A_mass=A_mass,
            I=I_eq,
            Av=Av,
            J=None,
            source=self.source,
            method=(
                "Equivalencia energética por tramos: ∫dx/A y ∫dx/I; "
                "A de peso obtenida de ∫A dx."
            ),
        )


def _gauss_01(order: int) -> tuple[np.ndarray, np.ndarray]:
    if order < 2:
        raise InputError("El orden de cuadratura debe ser al menos 2.")
    x, w = np.polynomial.legendre.leggauss(order)
    return (x + 1.0) / 2.0, w / 2.0


def default_sections() -> dict[str, SectionProperties]:
    deck = CellularDeckInput().properties()

    antenna = LinearTaperRectangle(
        name="Fuste de antena equivalente",
        b0=0.90,
        h0=4.50,
        b1=2.00,
        h1=2.965,
        source=(
            "Goyache Palomino (2019), pp. 22 y 58: secciones extremas "
            "4.50×0.90 m y 2.00×2.965 m."
        ),
        shear_area_ratio=1.0,
    ).properties()

    trestle = PiecewiseTaperRectangle(
        name="Puntal de caballete equivalente",
        segments=(
            TaperSegment(14.35, 1.20, 4.50, 1.20, 4.09),
            TaperSegment(15.13, 1.20, 4.09, 1.20, 2.00),
        ),
        source=(
            "Goyache Palomino (2019), pp. 39 y 59: tramos inferior y superior "
            "de 14.35 m y 15.13 m; secciones 1.20×4.50, 1.20×4.09 y 1.20×2.00 m."
        ),
        shear_area_ratio=1.0,
    ).properties()

    return {"deck": deck, "antenna": antenna, "trestle": trestle}
