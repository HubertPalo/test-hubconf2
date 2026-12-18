# H.IAAC Model Registry

A central [PyTorch Hub](https://pytorch.org/hub/) registry for research models and published checkpoints developed by H.IAAC. It provides a stable interface for discovering and loading weights from different research repositories, together with structured metadata for the Model Zoo website.

The research repositories own the model implementations, training configurations and checkpoint downloads. This registry connects their existing Torch Hub entry points to published aliases, versions, and reproducible loading arguments. The same YAML files supply the architecture, dataset, task, pretraining method, publication and usage metadata for the catalog.

## Registered collections

| Repository | Pretrained | Downstream | Minerva requirement |
| --- | ---: | ---: | --- |
| [Benchmarking Encoders](https://github.com/H-IAAC/benchmarking-encoders-ssl-har) | 36 | 0 | `minerva==0.3.10b0` |
| [HAR Diffusion Representations](https://github.com/H-IAAC/HAR-Diffusion-Representations) | 24 | 24 | `minerva==0.3.11b0` |

The current registry contains 84 checkpoint aliases covering 10 model families and six standardized DAGHAR inertial-sensor datasets. The diffusion generators can also be instantiated as encoders using the same pretrained weights.

## Quick start

Install PyTorch, PyYAML, packaging and the Minerva version required by the selected research repository. The two collections specify different Minerva versions, so use a compatible Python environment for each collection.

### Discover available aliases

```python
import torch

registry = "HubertPalo/test-hubconf2:feat/model-registry"
aliases = torch.hub.list(registry, trust_repo=True, force_reload=True)
print(aliases)
```

The branch suffix selects the registry implementation on GitHub. After the registry is merged into the default branch, use `HubertPalo/test-hubconf2` to load that branch.

### Extract features with a pretrained encoder

```python
encoder = torch.hub.load(
    registry,
    "LFR_TS2VEC_MS",
    trust_repo=True,
    force_reload=True,
    version="latest",
)

encoder.eval()
windows = torch.randn(2, 6, 60, dtype=torch.float32)
with torch.inference_mode():
    features = encoder(windows)
print(features.shape)
```

### Extract representations from a pretrained diffusion model

```python
device = "cuda" if torch.cuda.is_available() else "cpu"

encoder = torch.hub.load(
    registry,
    "BIODIFFUSION_MS_GENERATOR",
    trust_repo=True,
    force_reload=True,
    version="latest",
    custom_encoder={
        "diffusion_timestep": 0,
        "encoder_depth": "50%",
        "pass_strategy": "single",
    },
    device=device,
)

x = torch.randn(2, 6, 60, device=device)
with torch.inference_mode():
    print("Encoder features:", encoder(x).shape)
```

The full generator is returned when `custom_encoder` is omitted. For a downstream diffusion alias, `head=True` loads the complete classifier and `head=False` returns its trained backbone. See the registered Python examples for each load mode and the appropriate input layout.

See [test.ipynb](test.ipynb) and [test_diffusion_models.ipynb](test_diffusion_models.ipynb) for additional examples.

## Repository structure

```text
.
├── hubconf.py
├── repositories.yaml
├── registry/
│   ├── models.yaml
│   ├── datasets.yaml
│   ├── ssl_methods.yaml
│   ├── tasks.yaml
│   └── checkpoints/
│       ├── benchmarking-encoders.yaml
│       └── har-diffusion.yaml
├── test.ipynb
└── test_diffusion_models.ipynb
```

| File | Purpose |
| --- | --- |
| `hubconf.py` | Registers aliases dynamically and delegates loading to the source repository. |
| `repositories.yaml` | Main registry. Defines repositories, their dependencies, publication metadata, parameters, load modes, examples and referenced YAML files. |
| `registry/models.yaml` | Independent model architectures, model types, architecture features and descriptions. |
| `registry/datasets.yaml` | Dataset IDs, collection membership, data types and standardized data profiles. |
| `registry/ssl_methods.yaml` | Self-supervised pretraining methods and their descriptions. |
| `registry/tasks.yaml` | Tasks supported by the datasets, such as human activity recognition. |
| `registry/checkpoints/` | Checkpoint definitions grouped by their source repository. |

All paths declared in `repositories.yaml` are relative to that file. The root `models.yaml` is a legacy checkpoint list. The current loader follows the `checkpoint_registry` paths in `repositories.yaml`.

## Registry schema

### Repository definitions

Each repository has a stable ID and a `repository_main` reference that points to its implementation. Its `checkpoint_registry` points to the YAML containing its registered aliases.

```yaml
repositories:
  benchmarking-encoders-2026:
    repository_main: H-IAAC/benchmarking-encoders-ssl-har
    requirements:
      - minerva==0.3.10b0
    checkpoint_registry: registry/checkpoints/benchmarking-encoders.yaml
```

Additional fields describe the publication, dependencies, supported parameters and Python examples. Model Zoo uses these fields to build its repository and model detail pages.

### Checkpoint definitions

A checkpoint has a unique ID, a public Torch Hub alias and the model, dataset and SSL method IDs. Its ordered `versions` list stores the arguments required by the actual loader.

```yaml
checkpoints:
  - id: lfr-ts2vec-ms
    alias: LFR_TS2VEC_MS
    model_id: ts2vec
    dataset_id: daghar_motionsense
    ssl_method_id: lfr
    role: pretrained
    load_mode: [encoder]
    computational_cost:
      macs: null
      num_parameters: null
    versions:
      - repo_id: benchmarking-encoders-2026
        entrypoint: lfr_ts2vec_ms
        checksum: 9e397bfc320a227f5ade9232d2288f1a7e5c21cdd71ae2da77aefb57eaae3b2c
        kwargs:
          role: pretrained
          head: false
```

- `role` describes the checkpoint's training stage (`pretrained` or `downstream`).
- `load_mode` lists the supported ways of using its weights, such as `encoder`, `generator` or `classifier`.
- `computational_cost` stores the total multiply-accumulate operations (MACs) and parameter count as raw numbers. Use `null` when a value has not been measured.
- `repo_id` and `entrypoint` identify the implementation that Torch Hub calls.
- `kwargs` fixes arguments for a particular alias version. Registered arguments take precedence over caller-provided arguments with the same name.
- `checksum` stores the model-state SHA-256 fingerprint for verification.

`role`, `load_mode`, `computational_cost` and entity IDs are catalog metadata. The runtime uses the selected version's repository, entry point, checksum and `kwargs` to load the model.

### Versions and verification

Use `version="latest"` to select the last version registered for an alias. Numeric versions are one-based, so `version=1` selects the first item in its `versions` list. Append a new version when publishing revised weights or loading arguments for an existing alias.

The central loader checks the registered package requirements and compares the returned model state against its checksum. A package-version mismatch or a different model-state checksum emits a warning. Optional arguments that change the returned object, such as including a classifier head or constructing a custom diffusion encoder, may produce a checksum warning for a different representation of the same registered weights.

## Add a new research collection

1. Register the source repository, its requirements, and its checkpoint YAML path in `repositories.yaml`.
2. Add any new model architectures, datasets, SSL methods or tasks to their corresponding registry files.
3. Add checkpoint aliases and versions to the repository's file in `registry/checkpoints/`, with valid entity and repository IDs, entry points, checksums and fixed arguments.
4. Describe the supported parameters and load mode examples in the repository definition. Example templates use `{{alias}}` and `{{version}}` to render code for the selected checkpoint.
5. Verify the aliases with `torch.hub.list` and load representative checkpoints using explicit version numbers.

The central registry discovers the checkpoint files listed by the repositories automatically. Training configuration and weight management remain the responsibility of each research repository.
