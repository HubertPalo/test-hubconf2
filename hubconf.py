from pathlib import Path as _Path
import hashlib
import torch as _torch
import yaml as _yaml
import warnings

dependencies = ["torch"]

_CONFIG_PATH = _Path(__file__).parent / "repositories.yaml"


def _verify_model(model, checksum):
    sha256 = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        tensor = tensor.detach().cpu().contiguous()
        sha256.update(name.encode("utf-8"))
        sha256.update(str(tensor.dtype).encode("utf-8"))
        sha256.update(str(tuple(tensor.shape)).encode("utf-8"))
        sha256.update(tensor.numpy().tobytes())
    return sha256.hexdigest() == checksum

def _load_config():
    with _CONFIG_PATH.open(encoding="utf-8") as f:
        return _yaml.safe_load(f) or {}

def _make_entrypoint(repository_config, model_version_config):
    repository_id = repository_config["repository_main"]
    model_id = model_version_config["entrypoint"]
    registered_code = model_version_config["checksum"]
    author_in_charge = repository_config["author_in_charge"]
    extra_kwargs = model_version_config.get("kwargs", {})
    def entrypoint_func(**kwargs):
        print("KWARGS", kwargs, extra_kwargs)
        kwargs.update(extra_kwargs)
        loaded_model = _torch.hub.load(repository_id, model_id, **kwargs)
        if not _verify_model(loaded_model, registered_code):
            general_message = f"Checksum mismatch: loaded model weights differ from the registered checksum."
            responsible = f"Please contact {author_in_charge}."
            warnings.warn(f"{general_message} {responsible}", UserWarning)
        return loaded_model
    entrypoint_func.__doc__ = (
        f"Load the {model_id} model from the {repository_id} repository."
    )
    return entrypoint_func

def _register_models():
    config = _load_config()

    model_configs = config.get("models", [])
    repos_configs = config.get("repositories", [])

    for model_config in model_configs:
        alias = model_config.get("alias", "")
        model_versions = model_config.get("versions",[])
        print(f"Model {alias} versions", model_versions)
        if not alias.isidentifier():
            raise ValueError(f"Invalid alias ({alias}).")
        if len(model_versions) == 0:
            continue
        try:
            model_version_config = model_versions[-1]
            repository_config = repos_configs[model_version_config["repo_id"]]
            globals()[alias] = _make_entrypoint(repository_config, model_version_config)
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