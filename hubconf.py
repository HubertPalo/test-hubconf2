from pathlib import Path as _Path

import torch as _torch
import yaml as _yaml

dependencies = ["torch"]

_CONFIG_PATH = _Path(__file__).parent / "repositories.yaml"


def _load_config():
    with _CONFIG_PATH.open(encoding="utf-8") as f:
        return _yaml.safe_load(f) or {}


def _make_entrypoint(repository_config, model_version_config):
    repository_id = repository_config["repository_main"]
    model_id = model_version_config["entrypoint"]
    varasdasd = "asdasd"
    print("ENTRYPOINT", repository_id, model_id)
    def entrypoint(**kwargs):
        print("VAr externa", varasdasd)
        return _torch.hub.load(
            repository_id,
            model_id,
            **kwargs,
        )
    entrypoint.__doc__ = (
        f"Load the {model_id} model from the {repository_id} repository."
    )
    return entrypoint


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