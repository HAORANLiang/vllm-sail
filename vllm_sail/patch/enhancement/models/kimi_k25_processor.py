# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Allow the Kimi-K2.5 vision processor to omit unsupported profiling flags."""

from __future__ import annotations

from vllm.transformers_utils.processors import kimi_k25 as _kimi_k25

from vllm_sail.patch.bodies import bind_body
from vllm_sail.patch.utils import patch

_MODULE = "vllm.transformers_utils.processors.kimi_k25"


def _with_upstream_globals(fn):
    return bind_body(fn, _kimi_k25)


@patch(
    _MODULE,
    "KimiK25Processor.__call__",
    reason=(
        "The Kimi-K2.5 checkpoint processor rejects do_rescale and do_normalize "
        "during multimodal profiling. Retry with the supported arguments."
    ),
    remove_when=(
        "vLLM passes only the flags the checkpoint vision processor accepts."
    ),
)
@_with_upstream_globals
def __call__(
    self,
    text: str | list[str] | None = None,
    vision_chunks: list[VisionChunk] | None = None,
    return_tensors: str | TensorType | None = None,
    do_rescale: bool = True,
    do_normalize: bool = True,
    **kwargs,
) -> BatchFeature:
    """Args:
        text: The text to be field to the model.
        vision_chunks: List of `VisionChunk` items to be processed.
            For image: `VisionChunkImage` with
              `type='image', image=PIL.Image`
            For video_chunk: `VisionChunkVideo` with
              `type='video_chunk', video_chunk=list[PIL.Image]`
    Returns:
        [`BatchFeature`]: A [`BatchFeature`] with the following fields:

        - **input_ids** -- list of token ids to be fed to a model.
        - **pixel_values** -- Pixel values to be fed to a model.
          Returned when `vision_chunks` is not `None`.
        - **grid_thws** -- list of image 3D grid in LLM.
          Returned when `vision_chunks` is not `None`.

    """
    if vision_chunks is not None:
        # PPU MODIFICATION: begin
        preprocess = self.image_processor.preprocess
        processor_kwargs = {
            "do_rescale": do_rescale,
            "do_normalize": do_normalize,
        }
        while True:
            try:
                mm_inputs = preprocess(
                    vision_chunks, return_tensors=return_tensors, **processor_kwargs
                )
                break
            except TypeError as exc:
                rejected = [
                    name for name in processor_kwargs
                    if f"unexpected keyword argument '{name}'" in str(exc)
                ]
                if not rejected:
                    raise
                for name in rejected:
                    del processor_kwargs[name]
        # PPU MODIFICATION: end
    else:
        mm_inputs = {}

    if text is not None:
        if not isinstance(text, list):
            text = [text]

        text_inputs = self.tokenizer(text)

        # Note: Modify in-place
        input_ids: list[list[int]] = text_inputs["input_ids"]  # type: ignore

        if vision_chunks is not None:
            num_tokens_per_chunk = [
                self.image_processor.media_tokens_calculator(chunk)
                for chunk in vision_chunks
            ]

            for i in range(len(input_ids)):
                new_input_ids = []
                for token in input_ids[i]:
                    if token == self.media_token_id:
                        new_input_ids.extend(
                            [self.media_token_id] * num_tokens_per_chunk.pop(0)
                        )
                    else:
                        new_input_ids.append(token)

                input_ids[i] = new_input_ids
    else:
        text_inputs = {}

    return BatchFeature(
        data={**text_inputs, **mm_inputs},
        tensor_type=return_tensors,
    )
