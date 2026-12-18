from pathlib import Path as _Path
import hashlib
import torch as _torch
import yaml as _yaml
import warnings
from importlib.metadata import version as get_package_version, PackageNotFoundError
from packaging.version import Version
import re


dependencies = ["torch"]

_CONFIG_PATH = _Path(__file__).parent / "repositories.yaml"


def _verify_requirements(repository_config):
    requirements = repository_config.get("requirements", [])
    for requirement in requirements:
        package_required, package_version_required = re.split('>=|==|<=', requirement)
        try:
            package_version_installed = get_package_version(package_required)
            if Version(package_version_installed) != Version(package_version_required):
                warnings.warn(
                    f"Package '{package_required}' versions required ({package_version_required}) and installed ({package_version_installed}) do not match."
                )
        except PackageNotFoundError:
            warnings.warn(f"Package '{package_required}' is not installed. Please install it.")
        
def _verify_model(model, checksum):
    sha256 = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        tensor = tensor.detach().cpu().contiguous()
        sha256.update(name.encode("utf-8"))
        sha256.update(str(tensor.dtype).encode("utf-8"))
        sha256.update(str(tuple(tensor.shape)).encode("utf-8"))
        sha256.update(tensor.numpy().tobytes())
    return sha256.hexdigest() == checksum

def _load_config(path=_CONFIG_PATH):
    with path.open(encoding="utf-8") as f:
        return _yaml.safe_load(f) or {}

def _make_entrypoint(repositories_config, model_config):
    def entrypoint_func(version="latest", **kwargs):
        if version not in ["latest"] + list(range(1, len(model_config["versions"]) + 1)):
            raise ValueError(f"Invalid version ({version}).")
        if version == "latest":
            version_config = model_config["versions"][-1]
        elif isinstance(version, int):
            version_config = model_config["versions"][version-1]
        extra_kwargs = version_config.get("kwargs", {})
        kwargs.update(extra_kwargs)
        repository_config = repositories_config[version_config["repo_id"]]
        _verify_requirements(repository_config)
        repository_id = repository_config["repository_main"]
        model_id = version_config["entrypoint"]
        registered_code = version_config["checksum"]
        loaded_model = _torch.hub.load(repository_id, model_id, **kwargs)
        if not _verify_model(loaded_model, registered_code):
            general_message = f"Checksum mismatch: loaded model weights differ from the registered checksum."
            responsible = f"Please contact the authors of the repository."
            warnings.warn(f"{general_message} {responsible}", UserWarning)
        return loaded_model
    entrypoint_func.__doc__ = (
        f"Load the model registered in the {model_config['alias']} alias. Found {len(model_config['versions'])} version(s)."
    )
    return entrypoint_func

def _register_models():
    config = _load_config()

    repos_configs = config.get("repositories", {})
    model_configs = []
    for repository in repos_configs.values():
        checkpoint_path = _CONFIG_PATH.parent / repository["checkpoint_registry"]
        model_configs.extend(_load_config(checkpoint_path).get("checkpoints", []))

    for model_config in model_configs:
        alias = model_config.get("alias", "")
        model_versions = model_config.get("versions",[])
        if not alias.isidentifier():
            raise ValueError(f"Invalid alias ({alias}).")
        if len(model_versions) == 0:
            continue
        try:
            # model_version_config = model_versions[-1]
            # repository_config = repos_configs[model_version_config["repo_id"]]
            globals()[alias] = _make_entrypoint(repos_configs, model_config)
        except Exception as e:
            print(e)
            continue
        


    # for repo in config.get("repositories", []):
    #     repository_id = repo["repository_id"]
    #     publisher = repo["publisher"]
    #     publication_year = repo["publication_year"]
    #     author = repo["author_in_charge"]
    #     author_initials = author[author.index("(")+1:author.index(")")]
    #     base_prefix = publisher + str(publication_year)[-2:] + author_initials

    #     for model in repo.get("models", []):
    #         name = f"{base_prefix}_{model['alias']}"

    #         if not name.isidentifier():
    #             raise ValueError(
    #                 f"El nombre {name!r} no es un identificador "
    #                 "Python válido. Usa guiones bajos en lugar "
    #                 "de guiones."
    #             )

    #         globals()[name] = _make_entrypoint(
    #             model, repository_id
    #         )


_register_models()