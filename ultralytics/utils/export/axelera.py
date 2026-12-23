# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import os
import shutil
import sysconfig
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ultralytics.utils import LOGGER, YAML
from ultralytics.utils.checks import check_requirements

AXELERA_SDK = "1.10.0"

# Compiler generation per chip. A model runs only on the chip it was compiled for.
AXELERA_TARGETS = {"metis": "omega", "europa": "europa"}

# Axelera exports mutate process-global state (the PATH env var below, plus any working-directory files the compiler
# emits), so a module-level lock serializes concurrent in-process exports. Cross-process Platform workers each hold
# their own lock and never contend.
_AXELERA_EXPORT_LOCK = threading.Lock()


def torch2axelera(
    model: torch.nn.Module,
    output_dir: Path | str,
    calibration_dataset: torch.utils.data.DataLoader,
    transform_fn: Callable[[Any], np.ndarray],
    model_name: str = "model",
    metadata: dict | None = None,
    prefix: str = "",
    name: str = "metis",
) -> str:
    """Convert a YOLO model to Axelera format.

    Args:
        model (torch.nn.Module): Source YOLO model for quantization.
        output_dir (Path | str): Directory to save the exported Axelera model.
        calibration_dataset (torch.utils.data.DataLoader): Calibration dataloader for quantization.
        transform_fn (Callable[[Any], np.ndarray]): Calibration preprocessing transform function.
        model_name (str, optional): Name for the compiled model. Defaults to "model".
        metadata (dict | None, optional): Optional metadata to save as YAML. Defaults to None.
        prefix (str, optional): Prefix for log messages. Defaults to "".
        name (str, optional): Chip to compile for, a key of `AXELERA_TARGETS`. Defaults to "metis".

    Returns:
        (str): Path to exported Axelera model directory.
    """
    # Serialize within the process: the steps below mutate process-global state (the PATH env var, plus any
    # working-directory files the compiler writes), so concurrent in-process exports must not overlap.
    with _AXELERA_EXPORT_LOCK:
        prev_env = {key: os.environ.get(key) for key in ("PATH", "AXELERA_DEVICE_DIR")}
        try:
            # The compiler runs `axkernelcc` from PATH, which is missing when the interpreter is launched
            # by absolute path instead of through an activated environment.
            os.environ["PATH"] = os.pathsep.join(filter(None, (sysconfig.get_path("scripts"), prev_env["PATH"])))
            if not check_requirements(
                [f"axelera-devkit[hf-transformers]=={AXELERA_SDK}", f"axelera-rt=={AXELERA_SDK}"],
                cmds="--extra-index-url https://software.axelera.ai/artifactory/api/pypi/axelera-pypi/simple",
            ):
                raise ModuleNotFoundError(f"Axelera export requires axelera-devkit and axelera-rt {AXELERA_SDK}.")
            from axelera import compiler

            # axkernelcc only finds its device files next to its own path under site-packages, not Debian dist-packages
            os.environ.setdefault("AXELERA_DEVICE_DIR", str(Path(compiler.__file__).parents[1]))
            from axelera.graph_compiler.annotator import AnnotatorConfig, annotate
            from axelera.graph_compiler.api import compile_single_graph
            from axelera.graph_compiler.config import CompilerConfig
            from axelera.graph_compiler.quantize import AxeleraQuantizerConfig, quantize_pt2e
            from axelera.graph_compiler.types import DType, Pipeline, TensorType
            from axelera.zoo import integrations
            from axelera.zoo.integrations import ultralytics as zoo

            LOGGER.info(f"\n{prefix} starting export with Axelera compiler for {name}...")

            output_dir = Path(output_dir).resolve()
            if output_dir.exists():
                shutil.rmtree(output_dir)

            device = next(model.parameters()).device
            images = [(torch.from_numpy(transform_fn(batch)).to(device),) for batch in calibration_dataset]
            spec = zoo.model_spec(model, tuple(images[0][0].shape[2:]))
            with tempfile.TemporaryDirectory(prefix="axelera_compile_") as compile_dir:
                config = CompilerConfig(
                    output_dir=compile_dir,
                    pipeline=Pipeline.GENERIC,
                    **integrations.compiler_settings(spec, generation=AXELERA_TARGETS[name]),
                )
                # Label the steps the chip cannot run, such as the top-k of an NMS-free head, to run on the host
                program = torch.export.export(model, images[0], strict=False)
                labelled = annotate(program, AnnotatorConfig.for_compile(config)).module()
                quantized = quantize_pt2e(
                    labelled,
                    images[0],
                    calibration_inputs=images,
                    config=AxeleraQuantizerConfig(**integrations.quantizer_settings(spec)),
                )
                axm = compile_single_graph(quantized, config, (TensorType(shape=spec.input_size, dtype=DType.FLOAT32),))
                output_dir.mkdir(parents=True)
                shutil.move(axm, output_dir / f"{model_name}.axm")

            if metadata is not None:
                if decode := zoo.tail(spec):  # a runtime kernel that decodes this head faster than the exported graph
                    metadata = {**metadata, "decode": decode.as_spec()}
                YAML.save(output_dir / "metadata.yaml", metadata)

            return str(output_dir)
        finally:
            for key, value in prev_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
