"""Derive the two native JAX-CFD configs from local constants only."""
from pathlib import Path
import pickletools
import sys
import numpy as np
from objects import PINS,DT,checked,conv_macs,LAYERS,HERE
MATCH=HERE.parent/"match"
sys.path.insert(0,str(MATCH))
from rules import step_count,array_id


def settings(key):
    flow="forcings.kolmogorov_forcing."
    physics="NavierStokesPhysicsSpecs."
    model="ModularStepModel."
    spec={flow+"wavenumber":"4",flow+"scale":"1.0",flow+"linear_coefficient":"-0.1",
          "DENSITY":"1.",physics+"density":"1.",physics+"viscosity":"0.001",
          physics+"forcing_module":"@kolmogorov_forcing",
          "get_physics_specs.physics_specs_cls":"@NavierStokesPhysicsSpecs",
          "get_model_cls.model_cls":"@ModularStepModel"}
    if key=="lc":
        entry=("aligned_array_encoder","aligned_array_decoder","learned_corrector")
        spec.update({"transformed.base_interpolation_module":"@interpolations.lax_wendroff",
              "transformed.transformation":"@interpolations.tvd_limiter_transformation",
              "self_advection.advection_module":"@modular_advection",
              "modular_advection.c_interpolation_module":"@transformed",
              "modular_advection.u_interpolation_module":"@linear",
              "modular_navier_stokes_model.convection_module":"@self_advection",
              "forward_tower_factory.num_hidden_channels":"64",
              "forward_tower_factory.num_hidden_layers":"6",
              "velocity_corrector_network.tower_factory":"@forward_tower_factory",
              "learned_corrector.base_solver_module":"@modular_navier_stokes_model",
              "learned_corrector.corrector_module":"@velocity_corrector_network"})
        for k,v in (("inputs","0.2"),("outputs","0.01")):
            label=k+"/towers.fixed_scale"
            spec[label+".rescaled_one"]=v
            spec["forward_tower_factory."+k[:-1]+("s" if k=="inputs" else "")+
                 "_scale_fn"]="@"+label
    elif key=="epd":
        entry=("encoders.stack_last_n_state_encoder","decoders.channels_split_decoder",
               "time_derivative_network_model")
        spec.update(NUM_HIDDEN_CHANNELS="64",NUM_BLOCKS="4",NDIM="2")
        for part,n in (("encode",0),("process",2),("decode",1)):
            label=part+"/"
            f=label+"forward_tower_factory."
            m=label+"tower_module."
            proc=part=="process"
            spec.update({f+"num_hidden_layers":str(n),f+"num_hidden_channels":"%NUM_HIDDEN_CHANNELS",
                         f+"kernel_size":"3" if proc else "5",f+"rates":"(1, 2)" if proc else "1",
                         m+"name":repr(part)})
            direct=label+"forward_tower_factory"
            if proc:
                r=label+"residual_block_tower_factory"
                spec.update({f+"output_dilation_rate":"1",f+"output_kernel_size":"3",
                             r+".num_blocks":"%NUM_BLOCKS",r+".block_factory":"@"+direct,
                             m+"tower_factory":"@"+r})
            else:
                spec.update({m+"tower_factory":"@"+direct,
                            m+"num_output_channels":"%NDIM" if part=="decode" else "%NUM_HIDDEN_CHANNELS"})
        spec["time_derivative_network_model.derivative_modules"]="("+", ".join(
            "@"+k+"/tower_module" for k in ("encode","process","decode"))+",)"
        spec["encoders.stack_last_n_state_encoder.n"]="1"
    else:
        raise ValueError("unknown network")
    spec.update({model+kind+"_module":"@"+m for kind,m in zip(("encoder","decoder","advance"),entry)})
    return spec


def verify(folder,key):
    """Compare only. A repeated assignment in LC has exactly the same value."""
    p=PINS[key]
    params=checked(folder,key)
    raw=(Path(folder)/p.name).read_bytes()
    p.read(raw)
    [text]=[v for _,v,i in pickletools.genops(raw) if i==p.config_pos]
    observed={}
    for ln in text.splitlines():
        if ln.strip() and not ln.lstrip().startswith("#"):
            lhs,rhs=map(str.strip,ln.split("=",1))
            if lhs in observed and observed[lhs]!=rhs:
                raise ValueError("different assignments")
            observed[lhs]=rhs
    if observed!=settings(key):
        raise ValueError(set(observed.items())^set(settings(key).items()))
    return params


def model(key):
    from learned import li
    if li.jax_cfd.__version__!="0.1.0":
        raise ValueError("unexpected JAX-CFD")
    li.gin.clear_config()
    li.gin.parse_config("\n".join(k+" = "+v for k,v in settings(key).items()))
    spec=li.physics_specifications.get_physics_specs()
    if spec.viscosity!=.001 or spec.density!=1.:
        raise ArithmeticError("unexpected flow")
    return li.model_builder.get_model_cls(li.grid(64),DT,spec)


def advance(key):
    from learned import li
    return li._advance(model(key))


def executable(key,params,x):
    import jax
    f=advance(key)
    lowered=jax.jit(f).lower(params,x)
    source=lowered.as_text()
    if source.count("stablehlo.convolution")!=LAYERS[key]:
        raise ArithmeticError("unexpected network size")
    jit=lowered.compile()
    code=jit.as_text()
    details=dict(conv=LAYERS[key],fft=code.count("fft_type=RFFT"),ifft=code.count("fft_type=IRFFT"),
                 graph_mac=sum(int(np.prod(layer["w"].shape)) for layer in params.values())*64**2,
                 lowered=array_id(np.frombuffer(source.encode(),dtype=np.uint8)),
                 compiled=array_id(np.frombuffer(code.encode(),dtype=np.uint8)))
    if details["graph_mac"]!=conv_macs(key):
        raise ArithmeticError(("convolution count",details))
    return jit,details
