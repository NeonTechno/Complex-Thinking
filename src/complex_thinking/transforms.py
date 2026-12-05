"""Geometric coordinate transformations for the phase-geometry experiments.

Every transformation acts on a batch of 2-D points ``x`` of shape
``[batch, 2]`` (or on the first two columns of wider batches) and returns a
new tensor. The label paired with each point is unchanged: all transforms act
on the coordinate representation only, so the Bayes-optimal decision is
invariant to them and any measured accuracy drop reflects representation
brittleness of the trained model, not a change of the task.

Exact mathematics (points treated as complex numbers z = x + i*y):

- Rotation by angle alpha (counter-clockwise):
      R(alpha) z = exp(i*alpha) * z
      |R z| = |z|,  arg(R z) = arg(z) + alpha  (mod 2*pi)
  Rotation is an isometry: distances and magnitudes are preserved and the
  phase of every complex encoding is shifted by exactly alpha.

- Reflection across the x-axis:  z -> conj(z) = x - i*y
      arg(conj z) = -arg(z),  |conj z| = |z|
  Reflection across the y-axis:   z -> -conj(z) = -x + i*y
      arg = pi - arg(z) (mod 2*pi)
  Reflections reverse orientation: the phase transformation is an
  anti-rotation, theta -> -theta, not a translation of the phase.

- Translation by (tx, ty):  z -> z + t  with t = tx + i*ty
      arg(z + t) is a nonlinear function of arg(z) and |z|; the additive
      phase structure is destroyed whenever |t| is comparable to |z|.

- Uniform scaling by s > 0:  z -> s*z
      |s z| = s|z|,  arg(s z) = arg(z)
  Uniform scaling preserves the phase exactly and rescales the magnitude.

- Anisotropic scaling:  (x, y) -> (sx*x, sy*y), i.e. z -> (sx*Re z) + i*(sy*Im z)
      arg(z') = atan2(sy*sin(theta), sx*cos(theta)),
      tan(arg z') = (sy/sx) * tan(arg z)
  Anisotropic scaling warps the phase nonlinearly and destroys the identity
  arg = f(coordinate angle); phase is no longer a coherent coordinate.

- Feature permutation (swap x and y):  z -> y + i*x = i * conj(z)
      arg = pi/2 - arg(z) (mod 2*pi),  |.| preserved
  Equivalent to reflection across the diagonal followed by a 90-degree
  rotation; it is an orientation-reversing isometry.

Composition order for combined transforms (applied right to left on points):
      x -> scale_anisotropic -> rotate -> translate
i.e. T(z) = s_aniso . R(alpha) . z + t.
"""

import math

import torch


def _check_2d(x: torch.Tensor) -> None:
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("Expected a tensor of shape [batch, >=2].")


def rotate(x: torch.Tensor, degrees: float) -> torch.Tensor:
    """Rotate the first two coordinates counter-clockwise by ``degrees``.

    [x'; y'] = [[cos a, -sin a], [sin a, cos a]] [x; y],  a = degrees * pi / 180
    Equivalent to z -> exp(i*a) * z.
    """
    _check_2d(x)
    angle = math.radians(degrees)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    rotation = torch.tensor([[cos_a, -sin_a], [sin_a, cos_a]], dtype=x.dtype, device=x.device)
    out = x.clone()
    out[:, :2] = x[:, :2] @ rotation.T
    return out


def reflect_x(x: torch.Tensor) -> torch.Tensor:
    """Reflect across the x-axis: (x, y) -> (x, -y), i.e. z -> conj(z)."""
    _check_2d(x)
    out = x.clone()
    out[:, 1] = -out[:, 1]
    return out


def reflect_y(x: torch.Tensor) -> torch.Tensor:
    """Reflect across the y-axis: (x, y) -> (-x, y), i.e. z -> -conj(z)."""
    _check_2d(x)
    out = x.clone()
    out[:, 0] = -out[:, 0]
    return out


def translate(x: torch.Tensor, tx: float, ty: float) -> torch.Tensor:
    """Translate: (x, y) -> (x + tx, y + ty), i.e. z -> z + (tx + i*ty)."""
    _check_2d(x)
    out = x.clone()
    shift = torch.tensor([tx, ty], dtype=x.dtype, device=x.device)
    out[:, :2] = out[:, :2] + shift
    return out


def scale_uniform(x: torch.Tensor, factor: float) -> torch.Tensor:
    """Scale both coordinates by ``factor``: z -> s*z. Phase is preserved."""
    if factor <= 0:
        raise ValueError("Scale factor must be positive.")
    _check_2d(x)
    out = x.clone()
    out[:, :2] = out[:, :2] * factor
    return out


def scale_anisotropic(x: torch.Tensor, sx: float, sy: float) -> torch.Tensor:
    """Scale coordinates independently: (x, y) -> (sx*x, sy*y).

    Warps the phase: arg(z') = atan2(sy*sin(theta), sx*cos(theta)).
    """
    if sx <= 0 or sy <= 0:
        raise ValueError("Scale factors must be positive.")
    _check_2d(x)
    out = x.clone()
    out[:, 0] = out[:, 0] * sx
    out[:, 1] = out[:, 1] * sy
    return out


def permute_features(x: torch.Tensor) -> torch.Tensor:
    """Swap the first two coordinates: z -> y + i*x = i*conj(z)."""
    _check_2d(x)
    out = x.clone()
    out[:, :2] = x[:, [1, 0]]
    return out


def combined_transform(
    x: torch.Tensor,
    degrees: float = 0.0,
    scale: float = 1.0,
    translation: tuple[float, float] = (0.0, 0.0),
    anisotropy: float = 1.0,
) -> torch.Tensor:
    """Compose anisotropic scaling, then rotation, then translation.

    T(z) = (sx * R(alpha) z.x, sy * R(alpha) z.y) + t with sx=scale,
    sy=scale/anisotropy. ``anisotropy`` = 1 recovers a uniform scale.
    """
    _check_2d(x)
    out = rotate(x, degrees)
    out = scale_anisotropic(out, scale, scale / anisotropy)
    out = translate(out, translation[0], translation[1])
    return out


def random_transform(
    x: torch.Tensor,
    seed: int,
    max_degrees: float = 360.0,
    scale_range: tuple[float, float] = (0.75, 1.5),
    max_translation: float = 0.5,
) -> tuple[torch.Tensor, dict]:
    """Sample one random composition of rotation, scale and translation.

    Returns the transformed tensor and the sampled parameters for logging.
    Uses a dedicated torch.Generator so the sampling is reproducible and
    independent of the global RNG state.
    """
    generator = torch.Generator().manual_seed(seed)
    degrees = (torch.rand((), generator=generator).item() - 0.5) * 2 * max_degrees
    low, high = scale_range
    scale = low + (high - low) * torch.rand((), generator=generator).item()
    tx = (torch.rand((), generator=generator).item() - 0.5) * 2 * max_translation
    ty = (torch.rand((), generator=generator).item() - 0.5) * 2 * max_translation
    transformed = combined_transform(x, degrees=degrees, scale=scale, translation=(tx, ty))
    parameters = {
        "degrees": degrees,
        "scale": scale,
        "tx": tx,
        "ty": ty,
    }
    return transformed, parameters


def eval_transformations(
    rotation_angles: list[float] | None = None,
    scales: list[float] | None = None,
    combined_specs: list[dict] | None = None,
) -> list[dict]:
    """Build a logged specification list of evaluation-time transformations.

    Each entry is {'name', 'apply': callable(x), 'parameters': {...}} so the
    exact transformation used for every evaluation row is recorded.
    """
    specs: list[dict] = []
    specs.append({"name": "identity", "apply": lambda x: x, "parameters": {}})
    for degrees in rotation_angles or []:
        specs.append(
            {
                "name": f"rot_{degrees:g}deg",
                "apply": lambda x, d=degrees: rotate(x, d),
                "parameters": {"degrees": degrees},
            }
        )
    specs.append(
        {
            "name": "reflect_x",
            "apply": reflect_x,
            "parameters": {"axis": "x"},
        }
    )
    specs.append(
        {
            "name": "reflect_y",
            "apply": reflect_y,
            "parameters": {"axis": "y"},
        }
    )
    specs.append(
        {
            "name": "permute_xy",
            "apply": permute_features,
            "parameters": {"permutation": [1, 0]},
        }
    )
    for scale in scales or []:
        specs.append(
            {
                "name": f"scale_{scale:g}",
                "apply": lambda x, s=scale: scale_uniform(x, s),
                "parameters": {"scale": scale},
            }
        )
    specs.append(
        {
            "name": "anisotropy_1p5",
            "apply": lambda x: scale_anisotropic(x, 1.5, 1.0),
            "parameters": {"sx": 1.5, "sy": 1.0},
        }
    )
    specs.append(
        {
            "name": "anisotropy_0p75",
            "apply": lambda x: scale_anisotropic(x, 1.0, 1.5),
            "parameters": {"sx": 1.0, "sy": 1.5},
        }
    )
    for index, spec in enumerate(combined_specs or []):
        name = spec.pop("name", f"combined_{index}")
        specs.append(
            {
                "name": name,
                "apply": lambda x, s=dict(spec): combined_transform(x, **s),
                "parameters": dict(spec),
            }
        )
    return specs
