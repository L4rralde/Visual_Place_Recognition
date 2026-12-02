import sys, os
from dataclasses import dataclass

import torch


DOWNLOAD_URL = "https://github.com/L4rralde/Visual_Place_Recognition/releases/download/v0.2_weights/"
dependencies = ['torch']


@dataclass
class _Config:
    backbone_arch: str
    backbone_config: dict
    salad_config: dict
    url: str


_da3_giant_config = _Config(
    backbone_arch='da3-giant',
    backbone_config={"return_token": True},
    salad_config={
        "cluster_dim": 128,
        "hidden_dim": 1024,
        "num_clusters": 64,
        "token_dim": 256
    },
    url=f"{DOWNLOAD_URL}/da3_salad_giant.pth"
)

_da3_large_config = _Config(
    backbone_arch='da3-large',
    backbone_config={"return_token": True},
    salad_config={
        "cluster_dim": 128,
        "num_clusters": 64,
        "token_dim": 256
    },
    url=f"{DOWNLOAD_URL}/da3_salad_large.pth"
)

_da3_base_config = _Config(
    backbone_arch='da3-base',
    backbone_config={"return_token": True},
    salad_config={
        'cluster_dim': 128,
        'num_clusters': 64,
        'token_dim': 256,
    },
    url=f"{DOWNLOAD_URL}/da3_salad_base.pth"
)

_da3_small_config = _Config(
    backbone_arch='da3-small',
    backbone_config={"return_token": True},
    salad_config={
        'cluster_dim': 128,
        'num_clusters': 64,
        'token_dim': 256,
    },
    url=f"{DOWNLOAD_URL}/da3_salad_small.pth"
)

_vggt_config = _Config(
    backbone_arch='vggt',
    backbone_config={"return_token": True},
    salad_config={
        "cluster_dim": 128,
        "num_clusters": 64,
        "token_dim": 256
    },
    url=f"{DOWNLOAD_URL}/vggt_salad.pth"
)

PROBING_URL = "https://github.com/L4rralde/Visual_Place_Recognition/releases/download/vggt_probing/"

_vggt_l19_config = _Config(
    backbone_arch='vggt',
    backbone_config={
        "return_token": True,
        "norm_layer": False,
        "probing_from_layer": 19,
    },
    salad_config={
        "cluster_dim": 128,
        "num_clusters": 64,
        "token_dim": 256
    },
    url=f"{PROBING_URL}/vggt_l19_salad.pth"
)

_vggt_l19_2adap_config = _Config(
    backbone_arch='vggt',
    backbone_config={
        "return_token": True,
        "norm_layer": False,
        "probing_from_layer": 17,
        "adapter_depth": 2
    },
    salad_config={
        "cluster_dim": 128,
        "num_clusters": 64,
        "token_dim": 256
    },
    url=f"{PROBING_URL}/vggt_l19_2adap_salad.pth"
)

_vggt_l19_4adap_config = _Config(
    backbone_arch='vggt',
    backbone_config={
        "return_token": True,
        "norm_layer": False,
        "probing_from_layer": 15,
        "adapter_depth": 4
    },
    salad_config={
        "cluster_dim": 128,
        "num_clusters": 64,
        "token_dim": 256
    },
    url=f"{PROBING_URL}/vggt_l19_4adapters.pth"
)


VGGT_LORA_URL = "https://github.com/L4rralde/Visual_Place_Recognition/releases/download/vggt_lora_pre_weights/"

_vggt_l19_2adap_lora_config = _Config(
    backbone_arch='vggt',
    backbone_config={
        "return_token": True,
        "norm_layer": False,
        "probing_from_layer": 17,
        "adapter_depth": 2,
        "lora": True,
        "lora_rank": 8
    },
    salad_config={
        "cluster_dim": 128,
        "num_clusters": 64,
        "token_dim": 256
    },
    url=f"{VGGT_LORA_URL}/vggt_l17_2_lora.ckpt"
)

_vggt_l19_4adap_lora_config = _Config(
    backbone_arch='vggt',
    backbone_config={
        "return_token": True,
        "norm_layer": False,
        "probing_from_layer": 15,
        "adapter_depth": 4,
        "lora": True,
        "lora_rank": 8
    },
    salad_config={
        "cluster_dim": 128,
        "num_clusters": 64,
        "token_dim": 256
    },
    url=f"{VGGT_LORA_URL}/vggt_l15_4_lora.ckpt"
)


_mapanything_config = _Config(
    backbone_arch='map_anything',
    backbone_config={"return_token": True},
    salad_config={
        "cluster_dim": 128,
        "num_clusters": 64,
        "token_dim": 256
    },
    url="{DOWNLOAD_URL}/mapanything_salad.pth"
)


def _da3_salad(config: _Config, vpr_repo_path, **kwargs) -> torch.nn.Module:
    if vpr_repo_path not in sys.path:
        sys.path.insert(0, vpr_repo_path)
        sys.path.insert(0, os.path.join(vpr_repo_path, "submodules", "Depth-Anything-3"))
    from model_flavors.da3_salad import DA3Salad
    from vpr.models.backbones.da3.da3 import da3_from_pretained
    backbone_arch = config.backbone_arch
    backbone_config = config.backbone_config
    salad_config = config.salad_config
    url = config.url
    da3 = da3_from_pretained(backbone_arch, **kwargs)
    da3_salad = DA3Salad(da3, backbone_config, salad_config)
    salad_state_dict = torch.hub.load_state_dict_from_url(url, map_location='cpu')
    da3_salad.aggregator.load_state_dict(salad_state_dict)

    return da3_salad

#Final release. DA3 best probed model.
def da3_salad_giant(vpr_repo_path: str, **kwargs) -> torch.nn.Module:
    return _da3_salad(_da3_giant_config, vpr_repo_path, **kwargs)

#Final release. DA3 best probed model
def da3_salad_large(vpr_repo_path: str, **kwargs) -> torch.nn.Module:
    return _da3_salad(_da3_large_config, vpr_repo_path, **kwargs)

#Final release. DA3 best probed model
def da3_salad_base(vpr_repo_path: str, **kwargs) -> torch.nn.Module:
    return _da3_salad(_da3_base_config, vpr_repo_path, **kwargs)

#Final release. DA3 best probed model.
def da3_salad_small(vpr_repo_path: str, **kwargs) -> torch.nn.Module:
    return _da3_salad(_da3_small_config, vpr_repo_path, **kwargs)

#Final release Probing. Last layer VGGT-based model.
def vggt_salad(vpr_repo_path: str, **kwargs) -> torch.nn.Module:
    if vpr_repo_path not in sys.path:
        sys.path.insert(0, vpr_repo_path)
        sys.path.insert(0, os.path.join(vpr_repo_path, "submodules", "vggt"))
    from model_flavors.vggt_salad import VggtSalad
    from vpr.models.backbones.vggt import load_pretrained_vggt

    backbone_arch = _vggt_config.backbone_arch
    backbone_config = _vggt_config.backbone_config
    salad_config = _vggt_config.salad_config
    vggt = load_pretrained_vggt()
    vggt_salad = VggtSalad(vggt, backbone_config, salad_config)
    url = _vggt_config.url
    salad_state_dict = torch.hub.load_state_dict_from_url(url, map_location='cpu')
    vggt_salad.aggregator.load_state_dict(salad_state_dict)

    return vggt_salad

#Final release. VGGT-SALAD (best layer, 19) without adapters
def vggt_l19_salad(vpr_repo_path: str, **kwargs) -> torch.nn.Module:
    if vpr_repo_path not in sys.path:
        sys.path.insert(0, vpr_repo_path)
        sys.path.insert(0, os.path.join(vpr_repo_path, "submodules", "vggt"))
    from model_flavors.vggt_salad import VggtSalad
    from vpr.models.backbones.vggt import load_pretrained_vggt
    backbone_arch = _vggt_l19_config.backbone_arch
    backbone_config = _vggt_l19_config.backbone_config
    salad_config = _vggt_l19_config.salad_config
    vggt = load_pretrained_vggt()
    vggt_salad = VggtSalad(vggt, backbone_config, salad_config)
    url = _vggt_l19_config.url
    salad_state_dict = torch.hub.load_state_dict_from_url(url, map_location='cpu')
    vggt_salad.aggregator.load_state_dict(salad_state_dict)
    return vggt_salad

#Final release. VeGGieT SALAD + but full adaptation (No LoRA). Ablation study.
def vggt_l19_salad_adapters(vpr_repo_path: str, **kwargs) -> torch.nn.Module:
    if vpr_repo_path not in sys.path:
        sys.path.insert(0, vpr_repo_path)
        sys.path.insert(0, os.path.join(vpr_repo_path, "submodules", "vggt"))
    from model_flavors.vggt_salad import VggtSalad
    from vpr.models.backbones.vggt import load_pretrained_vggt
    backbone_arch = _vggt_l19_2adap_config.backbone_arch
    backbone_config = _vggt_l19_2adap_config.backbone_config
    salad_config = _vggt_l19_2adap_config.salad_config
    vggt = load_pretrained_vggt()
    vggt_salad = VggtSalad(vggt, backbone_config, salad_config)
    url = _vggt_l19_2adap_config.url
    learned_state = torch.hub.load_state_dict_from_url(url, map_location='cpu')
    vggt_salad.load_state_dict(learned_state, strict=False)
    return vggt_salad

#Final release. VeGGieT SALAD ++ but full adapters (No LoRA, 4 adapters). Ablation study.
def vggt_l19_salad_deep_adapters(vpr_repo_path: str, **kwargs) -> torch.nn.Module:
    if vpr_repo_path not in sys.path:
        sys.path.insert(0, vpr_repo_path)
        sys.path.insert(0, os.path.join(vpr_repo_path, "submodules", "vggt"))
    from model_flavors.vggt_salad import VggtSalad
    from vpr.models.backbones.vggt import load_pretrained_vggt
    backbone_arch = _vggt_l19_4adap_config.backbone_arch
    backbone_config = _vggt_l19_4adap_config.backbone_config
    salad_config = _vggt_l19_4adap_config.salad_config
    vggt = load_pretrained_vggt()
    vggt_salad = VggtSalad(vggt, backbone_config, salad_config)
    url = _vggt_l19_4adap_config.url
    learned_state = torch.hub.load_state_dict_from_url(url, map_location='cpu')
    vggt_salad.load_state_dict(learned_state, strict=False)
    return vggt_salad


def __vggt_salad_adapters(_config: _Config, vpr_repo_path: str, **kwargs) -> torch.nn.Module:
    if vpr_repo_path not in sys.path:
        sys.path.insert(0, vpr_repo_path)
        sys.path.insert(0, os.path.join(vpr_repo_path, "submodules", "vggt"))
    from model_flavors.vggt_salad import VggtSalad
    from vpr.models.backbones.vggt import load_pretrained_vggt
    backbone_arch = _config.backbone_arch
    backbone_config = _config.backbone_config
    salad_config = _config.salad_config
    vggt = load_pretrained_vggt()
    vggt_salad = VggtSalad(vggt, backbone_config, salad_config)
    url = _config.url
    learned_state = torch.hub.load_state_dict_from_url(url, map_location='cpu')
    vggt_salad.load_state_dict(learned_state, strict=False)
    return vggt_salad

# Final Release. Actual VeGGieT SALAD +
def vggt_sp_lora(vpr_repo_path: str, **kwargs) -> torch.nn.Module:
    return __vggt_salad_adapters(_vggt_l19_2adap_lora_config, vpr_repo_path, **kwargs)

# Final release. Not reported, but like VeGGieT SALAD + but 4 ViT blocks.
def vggt_spp_lora(vpr_repo_path: str, **kwargs) -> torch.nn.Module:
    return __vggt_salad_adapters(_vggt_l19_4adap_lora_config, vpr_repo_path, **kwargs)

def mapanything_salad(vpr_repo_path: str, **kwargs) -> torch.nn.Module:
    if vpr_repo_path not in sys.path:
        sys.path.insert(0, vpr_repo_path)
        sys.path.insert(0, os.path.join(vpr_repo_path, "submodules", "map-anything"))
    from model_flavors.mapanything_salad import MapAnythingSalad
    from vpr.models.backbones.mapanything import load_pretrained_mapanything

    backbone_arch = _mapanything_config.backbone_arch
    backbone_config = _mapanything_config.backbone_config
    salad_config = _mapanything_config.salad_config
    mapanything = load_pretrained_mapanything()
    mapanything_salad = MapAnythingSalad(mapanything, backbone_config, salad_config)
    url = _mapanything_config.url
    salad_state_dict = torch.hub.load_state_dict_from_url(url, map_location='cpu')
    mapanything_salad.aggregator.load_state_dict(salad_state_dict)

    return mapanything_salad


_vggt_omega_l20_config = _Config(
    backbone_arch="VGGT_OMEGA",
    backbone_config={
        "return_token": True,
        "norm_layer": False,
        "probing_from_layer": 20
    },
    salad_config={
        "cluster_dim": 128,
        "num_clusters": 64,
        "token_dim": 256
    },
    url='https://github.com/L4rralde/Visual_Place_Recognition/releases/download/vggt_omega_pre_weights/vggt_omega_l20_salad.ckpt'
)

# First time with vggto_s_pre. Deprecating
def vggto_s_pre(
    vpr_repo_path: str,
    vggt_omega_ckpt: str,
    **kwargs
) -> torch.nn.Module:
    if vpr_repo_path not in sys.path:
        sys.path.insert(0, vpr_repo_path)
        sys.path.insert(0, os.path.join(vpr_repo_path, "submodules", "vggt-omega"))

    from model_flavors.vggt_omega_salad import VggtOmegaSalad
    from vpr.models.backbones.vggt_omega import load_pretrained_vggt_omega

    backbone_arch = _vggt_omega_l20_config.backbone_arch
    backbone_config = _vggt_omega_l20_config.backbone_config
    salad_config = _vggt_omega_l20_config.salad_config

    vggt_omega = load_pretrained_vggt_omega(vggt_omega_ckpt)
    vggto_salad = VggtOmegaSalad(
        vggt_omega,
        backbone_config,
        salad_config
    )
    url = _vggt_omega_l20_config.url
    salad_state_dict = torch.hub.load_state_dict_from_url(url, map_location='cpu')
    vggto_salad.aggregator.load_state_dict(salad_state_dict)

    return vggto_salad


_vggt_omega_l18_2_lora_config = _Config(
    backbone_arch="VGGT_OMEGA",
    backbone_config={
        "return_token": True,
        "norm_layer": False,
        "probing_from_layer": 18,
        "adapter_depth": 2,
        "lora": True,
        "lora_rank": 16,
        "lora_alpha": 32,
    },
    salad_config={
        "cluster_dim": 128,
        "num_clusters": 64,
        "token_dim": 256
    },
    url='https://github.com/L4rralde/Visual_Place_Recognition/releases/download/vggt_omega_lora_pre/vggto_sp.ckpt'
)


#Deprecated. LoRA rank size bigger than enough.
def vggto_sp_pre(
    vpr_repo_path: str,
    vggt_omega_ckpt: str,
    **kwargs
) -> torch.nn.Module:
    if vpr_repo_path not in sys.path:
        sys.path.insert(0, vpr_repo_path)
        sys.path.insert(0, os.path.join(vpr_repo_path, "submodules", "vggt-omega"))

    from model_flavors.vggt_omega_salad import VggtOmegaSalad
    from vpr.models.backbones.vggt_omega import load_pretrained_vggt_omega

    backbone_arch = _vggt_omega_l18_2_lora_config.backbone_arch
    backbone_config = _vggt_omega_l18_2_lora_config.backbone_config
    salad_config = _vggt_omega_l18_2_lora_config.salad_config

    vggt_omega = load_pretrained_vggt_omega(vggt_omega_ckpt)
    vggto_salad = VggtOmegaSalad(
        vggt_omega,
        backbone_config,
        salad_config
    )

    url = _vggt_omega_l18_2_lora_config.url
    salad_state_dict = torch.hub.load_state_dict_from_url(url, map_location='cpu')
    missing, unexpected = vggto_salad.load_state_dict(salad_state_dict, strict=False)
    if unexpected:
        raise RuntimeError(f"Loaded unexpected parameters: {unexpected}")
    for p in missing:
        if 'lora' in p or p.startswith('aggregator'):
            raise RuntimeError(f"Missing trainable parameter: {p}")


    return vggto_salad


_vggt_omega_l18_2_lora_config_rev = _Config(
    backbone_arch="VGGT_OMEGA",
    backbone_config={
        "return_token": True,
        "norm_layer": False,
        "probing_from_layer": 18,
        "adapter_depth": 2,
        "lora": True,
        "lora_rank": 8,
        "lora_alpha": 16,
    },
    salad_config={
        "cluster_dim": 128,
        "num_clusters": 64,
        "token_dim": 256
    },
    url='https://github.com/L4rralde/Visual_Place_Recognition/releases/download/vggt_omega_lora_pre/vggto_182_lora.ckpt'
)


# Final release. Actual VeGGieT SALAD Omega.
def vggto_sp_rev(
    vpr_repo_path: str,
    vggt_omega_ckpt: str,
    **kwargs
) -> torch.nn.Module:
    if vpr_repo_path not in sys.path:
        sys.path.insert(0, vpr_repo_path)
        sys.path.insert(0, os.path.join(vpr_repo_path, "submodules", "vggt-omega"))

    from model_flavors.vggt_omega_salad import VggtOmegaSalad
    from vpr.models.backbones.vggt_omega import load_pretrained_vggt_omega

    backbone_arch = _vggt_omega_l18_2_lora_config_rev.backbone_arch
    backbone_config = _vggt_omega_l18_2_lora_config_rev.backbone_config
    salad_config = _vggt_omega_l18_2_lora_config_rev.salad_config

    vggt_omega = load_pretrained_vggt_omega(vggt_omega_ckpt)
    vggto_salad = VggtOmegaSalad(
        vggt_omega,
        backbone_config,
        salad_config
    )

    url = _vggt_omega_l18_2_lora_config_rev.url
    salad_state_dict = torch.hub.load_state_dict_from_url(url, map_location='cpu')
    missing, unexpected = vggto_salad.load_state_dict(salad_state_dict, strict=False)
    if unexpected:
        raise RuntimeError(f"Loaded unexpected parameters: {unexpected}")
    for p in missing:
        if 'lora' in p or p.startswith('aggregator'):
            raise RuntimeError(f"Missing trainable parameter: {p}")
    
    print("Returning VGGTO_SP_REV")

    return vggto_salad

_vggt_omega_l20_config_rev = _Config(
    backbone_arch="VGGT_OMEGA",
    backbone_config={
        "return_token": True,
        "norm_layer": False,
        "probing_from_layer": 20
    },
    salad_config={
        "cluster_dim": 128,
        "num_clusters": 64,
        "token_dim": 256
    },
    url="https://github.com/L4rralde/Visual_Place_Recognition/releases/download/vggto_20_rev/vggto_20.ckpt"
)


# Final release. Actual VGGTO-S (replaces vggto_s_pre). Used for Ablation studies (adapter depth). Corresponds to VGGT-Omega SALAD with no adapters.
def vggto_s_rev(
    vpr_repo_path: str,
    vggt_omega_ckpt: str,
    **kwargs
) -> torch.nn.Module:
    if vpr_repo_path not in sys.path:
        sys.path.insert(0, vpr_repo_path)
        sys.path.insert(0, os.path.join(vpr_repo_path, "submodules", "vggt-omega"))

    from model_flavors.vggt_omega_salad import VggtOmegaSalad
    from vpr.models.backbones.vggt_omega import load_pretrained_vggt_omega

    backbone_arch = _vggt_omega_l20_config_rev.backbone_arch
    backbone_config = _vggt_omega_l20_config_rev.backbone_config
    salad_config = _vggt_omega_l20_config_rev.salad_config

    vggt_omega = load_pretrained_vggt_omega(vggt_omega_ckpt)
    vggto_salad = VggtOmegaSalad(
        vggt_omega,
        backbone_config,
        salad_config
    )
    url = _vggt_omega_l20_config_rev.url
    salad_state_dict = torch.hub.load_state_dict_from_url(url, map_location='cpu')
    vggto_salad.aggregator.load_state_dict(salad_state_dict)

    return vggto_salad
