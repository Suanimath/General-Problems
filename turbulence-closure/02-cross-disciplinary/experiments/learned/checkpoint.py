"""Fixed Google LI model only. Never invoke unpickling or external config code."""
import hashlib
from pathlib import Path
import pickletools
import struct

import numpy as np

NAME = "LI_ckpt.pkl"
GENERATION = "1635548258119866"
URL = ("https://storage.googleapis.com/gresearch/jax-cfd/public_models/"
       + NAME + "?generation=" + GENERATION)
SIZE = 1_023_279
SHA = "eb65937929691a35f9394de91eeb7969bd1f9e8f05f1d43f50942d6a9f376c6c"
DT = 0.007012483601762931
H = 0.9992789132512176
PARAM_ROOT = "modular_step_model/~/navier_stokes_step_fn/fused_learned_interpolation/"
LAYERS = tuple(PARAM_ROOT + "periodic_conv_2d" + ("_" + str(i) if i else "")
               + "/~/conv2_d" for i in range(7))
# Reconstructed from the public notebook's fixed parameters. Compare to the
# file as inert text. No config, class, module or symbol is loaded from it.
CONFIG = """
towers.fixed_scale.rescaled_one = 0.2
forward_tower_factory.inputs_scale_fn = @towers.fixed_scale
forward_tower_factory.num_hidden_channels = 64
forward_tower_factory.num_hidden_layers = 6
FusedLearnedInterpolation.tower_factory = @forward_tower_factory
FusedLearnedInterpolation.tags = ('u', 'c')
FusedLearnedInterpolation.stencil_size = 4
modular_self_advection.interpolation_module = @FusedLearnedInterpolation
self_advection.advection_module = @modular_self_advection
ModularStepModel.advance_module = @modular_navier_stokes_model
ModularStepModel.encoder_module = @aligned_array_encoder
ModularStepModel.decoder_module = @aligned_array_decoder
get_model_cls.model_cls = @ModularStepModel

forcings.kolmogorov_forcing.scale = 1.0
forcings.kolmogorov_forcing.wavenumber = 4
forcings.kolmogorov_forcing.linear_coefficient = -0.1

DENSITY = 1.
NavierStokesPhysicsSpecs.density = 1.
NavierStokesPhysicsSpecs.viscosity = 0.001
NavierStokesPhysicsSpecs.forcing_module = @kolmogorov_forcing

get_physics_specs.physics_specs_cls = @NavierStokesPhysicsSpecs
"""

# Confirmed BINBYTES token positions, not payload addresses. Reject all other
# files *before* tokenizing. pickletools.genops only inspects literal tokens.
POSITIONS = ((362, 672), (5440, 5744), (153360, 153664), (301280, 301584),
             (449200, 449504), (597120, 597424), (745040, 745568))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def tensors(raw):
    """Return only numeric C arrays from the one whitelisted public object."""
    if type(raw) is not bytes or len(raw) != SIZE or digest(raw) != SHA:
        raise ValueError("wrong LI object size or SHA-256")
    tokens = [(op.name, a, p) for op, a, p in pickletools.genops(raw)]
    by_pos = {p: (name, a) for name, a, p in tokens}
    if (tokens[0] != ("PROTO", 3, 0) or tokens[-1] != ("STOP", None, SIZE - 1)
            or [p for name, _, p in tokens if name == "BINBYTES"] !=
            [p for pair in POSITIONS for p in pair]
            or tuple(a for name, a, _ in tokens if name == "BINUNICODE"
                     and a.startswith(PARAM_ROOT)) != LAYERS):
        raise ValueError("unexpected protocol, layer order or payload count")
    required = {
        38: ("BINUNICODE", "eval_params"), 212: ("BINUNICODE", "b"),
        629: ("BINUNICODE", "w"), 314: ("BINUNICODE", "f4"),
        334: ("BINUNICODE", "<"), 1022073: ("BINUNICODE", "model_time_step"),
        1022118: ("BINUNICODE", "f8"),
        1022160: ("SHORT_BINBYTES", struct.pack("<d", DT)),
        1022176: ("BINUNICODE", "model_config_str"),
        1022199: ("BINUNICODE", CONFIG), 1023260: ("BINUNICODE", "step"),
        1023271: ("BININT", 500000),
    }
    if any(by_pos.get(pos) != item for pos, item in required.items()):
        raise ValueError("unexpected numeric type, metadata, configuration or dt")
    params = {}
    for i, (b_pos, w_pos) in enumerate(POSITIONS):
        c_in, c_out = (2 if i == 0 else 64), (120 if i == 6 else 64)
        layer = {}
        for key, pos, shape in (("b", b_pos, (c_out,)),
                                ("w", w_pos, (3, 3, c_in, c_out))):
            data = by_pos[pos][1]
            if len(data) != 4 * np.prod(shape):
                raise ValueError("invalid numeric block length")
            a = np.frombuffer(data, dtype="<f4").reshape(shape)
            if not np.isfinite(a).all():
                raise ValueError("non-finite weight")
            layer[key] = a
        params[LAYERS[i]] = layer
    return params


def load(directory):
    """Read the pinned binary once, before inference or compilation."""
    with (Path(directory) / NAME).open("rb") as source:
        return tensors(source.read(SIZE + 1))


def manifest(params):
    return [{"name": name + "/" + key, "shape": list(a.shape),
             "dtype": a.dtype.str, "sha256": digest(a.tobytes())}
            for name, layer in params.items() for key, a in layer.items()]
