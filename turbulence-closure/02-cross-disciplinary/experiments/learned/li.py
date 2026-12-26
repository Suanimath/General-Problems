"""Google LI inference on 64x64 periodic staggered velocities. No file I/O."""
import functools
import gin
import haiku as hk
import jax
import jax.numpy as jnp
import jax_cfd
import numpy as np
from jax_cfd.base import grids, resize
from jax_cfd.ml import model_builder, physics_specifications
if __package__:
    from . import checkpoint
else:
    import checkpoint


N = 64
DT = checkpoint.DT
H = checkpoint.H
LIMIT = 1.0e8
DOMAIN = ((0., 2 * np.pi),) * 2


def real_dtype():
    return jnp.float64 if jax.config.x64_enabled else jnp.float32


def complex_dtype():
    return jnp.complex128 if jax.config.x64_enabled else jnp.complex64


def device_params(params):
    """Use original FP32 weights or their exact widening, in separate processes."""
    return jax.tree.map(lambda a: jnp.asarray(a, dtype=real_dtype()), params)


def grid(n):
    return grids.Grid((n, n), domain=DOMAIN)


def _build_model(*, modern_binding=False):
    # Only literal bindings defined in this source tree. Own this process's Gin state.
    gin.clear_config()
    gin.parse_config(checkpoint.CONFIG)
    if modern_binding:
        gin.parse_config("modular_navier_stokes_model.convection_module = @self_advection")
    physics = physics_specifications.get_physics_specs()
    if physics.viscosity != .001 or physics.density != 1.:
        raise ValueError("wrong LI physics")
    return model_builder.get_model_cls(grid(N), DT, physics)


@functools.cache
def _model():
    if jax_cfd.__version__ != "0.1.0":
        raise RuntimeError("Use pinned jax-cfd 0.1.0 first on PYTHONPATH. "
                           "Newer defaults can silently omit the CNN.")
    return _build_model()


def _advance(cls=None):
    cls = _model() if cls is None else cls

    def step(uv):
        solver = cls()
        state = solver.encode(tuple(c[None] for c in uv))
        return jnp.stack(solver.decode(solver.advance(state)))

    apply = hk.without_apply_rng(hk.transform(step)).apply
    return jax.vmap(apply, in_axes=(None, 0))


def make_step():
    """One original model step, (params, [batch,2,x,y]) -> face velocities."""
    return jax.jit(_advance())


def _wave(n, gaussian):
    # Normalized rFFT on real [y,x]. These coefficients are constants under jit.
    k = np.fft.rfftfreq(n, 1/n)[None, :]
    l = np.fft.fftfreq(n, 1/n)[:, None]
    s = k*k + l*l
    valid = (s > 0) & (k != n//2) & (l != -n//2)
    g = np.exp(-((4*np.pi/n)**2 / 24)*s) if gaussian else 1.
    dh = 2*np.pi/n
    face_u = np.exp(1j*dh*(k + l/2))*np.sinc(l/n)
    face_v = np.exp(1j*dh*(k/2 + l))*np.sinc(k/n)
    return k, l, s, valid, g, face_u, face_v


def _faces(z, n, gaussian):
    k, l, s, valid, g, fu, fv = _wave(n, gaussian)
    scale = np.divide(1., s*g, out=np.zeros_like(s), where=valid)
    multiplier = jnp.asarray(np.stack((1j*l*fu*scale, -1j*k*fv*scale)),
                             dtype=complex_dtype())
    uv = jnp.fft.irfft2(z[:, None] * multiplier, norm="forward")
    return jnp.swapaxes(uv, -1, -2)


def from_coarse(z):
    """Normalized filtered vorticity [batch, ky, kx] -> [batch, 2, x, y]."""
    if z.ndim != 3 or z.shape[1:] != (64, 33) or not jnp.iscomplexobj(z):
        raise ValueError("coarse requires complex [B,64,33]")
    return _faces(jnp.asarray(z, dtype=complex_dtype()), N, True)


def downsample_faces(uv):
    """Use the original finite-volume face restriction on staggered grid data."""
    if uv.ndim != 4 or uv.shape[1:] != (2, 256, 256) or jnp.iscomplexobj(uv):
        raise ValueError("native faces require real [B,2,256,256]")

    def restrict(pair):
        return jnp.stack(resize.downsample_staggered_velocity(
            grid(256), grid(N), tuple(pair)))
    return jax.vmap(restrict)(jnp.asarray(uv, dtype=real_dtype()))


def from_native(w):
    """Extra-information diagnostic only. Real [B,256,256] physical [x,y]."""
    if w.ndim != 3 or w.shape[1:] != (256, 256) or jnp.iscomplexobj(w):
        raise ValueError("native requires real [B,256,256]")
    z = jnp.fft.rfft2(jnp.swapaxes(jnp.asarray(w, dtype=real_dtype()), -1, -2),
                      norm="forward")
    return downsample_faces(_faces(z, 256, False))


def _ready(uv):
    if uv.ndim != 4 or uv.shape[1:] != (2, 64, 64) or jnp.iscomplexobj(uv):
        raise ValueError("faces require real [B,2,64,64]")
    return jnp.asarray(uv, dtype=real_dtype())


def observe(uv):
    """Remove MAC offsets/face integration, take curl, apply two-cell Gaussian."""
    k, l, _, valid, g, fu, fv = _wave(N, True)
    multiplier = jnp.asarray(np.stack((-1j*l*g*valid/fu, 1j*k*g*valid/fv)),
                             dtype=complex_dtype())
    transformed = jnp.fft.rfft2(jnp.swapaxes(_ready(uv), -1, -2), norm="forward")
    return jnp.sum(multiplier * transformed, axis=1)


def _encoder(mode):
    return {"coarse": from_coarse, "native": from_native,
            "faces": _ready, "native_faces": downsample_faces}[mode]


def make_encoder(mode="coarse"):
    return jax.jit(_encoder(mode))


def empty_stats(faces):
    b = faces.shape[0]
    return {"frames": jnp.int32(0), "steps": jnp.int32(0),
            "first_bad": jnp.zeros((b,), dtype=jnp.int32),
            "peak_speed2": jnp.zeros((b,), dtype=real_dtype())}


def step_count(frames):
    if type(frames) is not int or frames < 0:
        raise ValueError("frames must be a nonnegative integer")
    return (285*frames + 1)//2


def _block(frames, monitor, advance):
    if step_count(frames) == 0:
        raise ValueError("empty block")

    def run(params, faces, stats=None):
        faces = _ready(faces)
        if stats is None:
            stats = empty_stats(faces)
        if monitor:
            faces = jnp.where((stats["first_bad"] == 0)[:, None, None, None], faces, 0.)

        def one_step(_, carry):
            before, d = carry
            uv = advance(params, before)
            step = d["steps"] + 1
            if not monitor:
                return uv, {**d, "steps": step}
            live = d["first_bad"] == 0
            a = jnp.mean(uv[:, 0]**2 + uv[:, 1]**2, axis=(-2, -1))
            a = jnp.where(jnp.isfinite(a), a, jnp.inf)
            safe = live & (a <= LIMIT)
            first = jnp.where(live & ~safe, step, d["first_bad"])
            peak = jnp.maximum(d["peak_speed2"], jnp.where(live, a, 0.))
            return (jnp.where(safe[:, None, None, None], uv, 0.),
                    {**d, "steps": step, "first_bad": first, "peak_speed2": peak})

        def odd_pair(carry):
            end, d = one_step(None, carry)
            face_obs = (carry[0] + end)*.5
            if monitor:
                face_obs = jnp.where((d["first_bad"] == 0)[:, None, None, None],
                                     face_obs, 0.)
            return (end, d), face_obs

        def save(carry, _):
            # At an even frame the next odd one is 142.5 steps ahead.
            # At an odd frame we carry the upper bracket, not the average.
            left = jax.lax.fori_loop(0, 142, one_step, carry)
            index = left[1]["frames"] + 1
            (last, d), sample = jax.lax.cond(index % 2 == 1, odd_pair,
                                            lambda c: (c, c[0]), left)
            return (last, {**d, "frames": index}), observe(sample)

        (last, stats), z = jax.lax.scan(save, (faces, stats), None, length=frames)
        output = jnp.swapaxes(z, 0, 1)
        return (output, last, stats) if monitor else (output, last)
    return run


def make_block(n_pairs=5, odd=False, monitor=True):
    """JIT (params, faces, stats=None) -> (z, next_faces, stats) with monitor.

    Each call emits 2*n_pairs + int(odd) *new* frames in shape [B,F,64,33].
    Feed both next_faces and cumulative stats into the next monitored call.
    Without monitor return only (z, next_faces), start from an even frame.
    """
    if type(n_pairs) is not int or n_pairs < 0 or type(odd) is not bool:
        raise ValueError("invalid block length")
    return jax.jit(_block(2*n_pairs + int(odd), monitor, _advance()))


def make_rollout(frames=499, mode="coarse", monitor=False):
    """JIT (params, x) -> z, or (z, stats) with monitor, excluding t=0."""
    block = _block(frames, monitor, _advance())
    encode = _encoder(mode)

    def run(params, x):
        result = block(params, encode(x))
        return (result[0], result[2]) if monitor else result[0]
    return jax.jit(run)
